# Native AMD OCR on Windows x64

The x64 MSI and the x64 ZIP include this worker. Choose **AMD HIP** under
Settings, Advanced, OCR engine to request a compatible Radeon. **Automatic**
tries TensorRT first, then AMD HIP, DirectML, Vulkan and CPU. Check the
active engine in Settings after startup. The presets `msvc-amd`
and `msvc-hybrid` build it. The other presets leave `OKUREAD_ENABLE_AMD` off.

## Device and model checks

The worker searches hardware adapters in Windows high-performance order,
skipping other vendors. Automatic considers an integrated Radeon only when
it is the first hardware adapter. An explicit choice also allows integrated
Radeons later in the list. A candidate needs Shader Model 6 and a single
D3D12 node. HIP must have the same nonzero Windows adapter LUID, a matching
embedded code object, wave32 and sufficient workgroup and shared memory
capacity. If this adapter disappears after readiness, the read fails.

Windows Graphics Capture can deliver frames to a different GPU from the
one driving the display. A Windows 11 test used a virtual display with a
GeForce GTX 1070 first in the adapter list and a headless Radeon RX 6500 XT
second. Both Automatic and an explicit AMD HIP selection read the display on
the Radeon. Capture still depends on Windows and the display drivers. This
test did not exercise an Intel display adapter.

HIP runs the OCR networks. D3D12 on the same Radeon fits the ink, samples
colors and prepares the masks for **Cover original letters**. The native
overlay can switch the cover on or off without running OCR again.

The broker skips this candidate when neither `amdhip64_7.dll` nor
`amdhip64_6.dll` is present in the Windows system directory. The worker
loads the driver-provided HIP runtime there and verifies shared GPU
buffers, arithmetic, spatial
filters, matrix tiles, attention and compact class scores on the selected
device before reporting ready. A probe decline exits with code 78 and lets
the broker try the next eligible worker. A fault after readiness never
replays an accepted read on a different worker.
After a decline, Refresh can use the fallback without repeating the
probe until the session is revoked. During a read the broker allows up
to ten seconds after starting the HIP worker for it to report ready.
If that limit expires, the read fails and the next request can use a
different worker. An interrupted background preload still allows a
foreground attempt. An unexpected worker crash, a timed-out
read, an expired cancellation deadline or two consecutive device or inference
failures can exclude HIP on later requests. If Windows refuses to launch
the AMD executable because its image is incompatible or blocked, the
current request fails and the next can use a different worker. A normal
cancellation keeps HIP eligible. Memory and display errors keep their
original handling.
Switching engines in Settings and returning to Automatic allows a new probe.

The build includes separate kernels for gfx1030–gfx1036, gfx1100–gfx1103,
gfx1150–gfx1153 and gfx1200–gfx1201. RDNA 2 uses packed dot products. RDNA 3
and RDNA 4 use their respective wave matrix instructions for eligible
pointwise layers. Compiling a target does not establish Windows driver
support or OCR correctness on a card. Only gfx1034 (Radeon RX 6400 and RX
6500 XT) has been tested. On every other chip the worker reads a generated
word with all four models before it reports ready. A wrong result or an error
declines the card, and the broker continues with DirectML. Add a chip to that
check in `tools/directml/worker_main.cpp` after a full test on it.

The offline converter accepts only the four pinned ONNX sources from
`tools/directml/payload.json`. It folds supported operations, packs the
weights, and records the shapes, operation sequence and digests in the
binary. Keep `models/amd/{det,det_tiny,rec,rec_small}.bin` and the shared
`models/rec/medium/dictionary.bin` with the matching worker. Preparation
verifies the source bytes. The worker verifies the packed bytes and
dictionary before using them. No model downloads or runtime compilation
are required.

## Build and check

The build needs no AMD GPU, driver or SDK. Every build contains the kernels
for all 17 targets, whatever GPU the PC has. Tests that need an AMD GPU
report a skip without one. The `AMD build` workflow checks this on hosted
runners without a GPU. It cannot check OCR on a card.

Use the Windows x64 Visual Studio C++ tools and Python 3.11. The following
commands fetch every other pinned input, build the AMD, DirectML and CPU
workers and run the window-free tests. They need no Vulkan SDK. Run them in
PowerShell from an x64 Native Tools prompt, at the repository root.

```powershell
$env:OKUREAD_WORK_DIR = Join-Path $PWD '.work'
$env:TEMP = $env:TMP = (New-Item -ItemType Directory -Force "$env:OKUREAD_WORK_DIR\tmp").FullName
py -3.11 -m venv .work\venv
.work\venv\Scripts\python.exe -m pip install --only-binary=:all: --require-hashes -r tools\ci\portable-requirements.txt
.work\venv\Scripts\python.exe -B tools\ci\portable_inputs.py --work .work --amd
pwsh -NoProfile -File tools\ci\portable.ps1 -Arch x64 -Amd
```

The kernels need a Clang with the AMDGPU backend, ELF LLD and llvm-objdump
from the same distribution. The LLVM project's own Windows installer omits
this backend. LLVM 21.1.8 is the reference compiler. `--amd` stages the
conda-forge build of it in `.work\host`, where CMake looks first. Its machine
code matched Ubuntu's LLVM 21.1.8 on all 17 targets. AMD's experimental
TheRock Clang 24 for Windows also produces checked code objects. It uses a
newer spelling of the architecture in the HSA metadata. The build checks the
processor and subarchitecture against the requested target and the ELF
machine flags. To select tools explicitly, pass `OKUREAD_AMD_CLANG`,
`OKUREAD_AMD_LLD` and `OKUREAD_AMD_OBJDUMP` as CMake file paths. Keep the
disassembly checks enabled and rerun the device tests when changing compilers.

With Vulkan, the build uses the same pinned local models, DirectML SDK,
Vulkan SDK, ncnn, glslc, SPIRV-Cross and DXC inputs as `msvc-directml`.
The fallback workers use those runtimes. HIP inference needs no HIP SDK,
rocBLAS or MIOpen installation.

Run in PowerShell from the repository root with the pinned portable
inputs already staged under the work directory.

```powershell
$env:OKUREAD_WORK_DIR = Join-Path $PWD '.work'
$scratch = Join-Path $env:OKUREAD_WORK_DIR ('amd-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $scratch | Out-Null
$env:TEMP = $env:TMP = $env:TMPDIR = $scratch
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
.\tools\build.ps1 -Preset msvc-amd
$bin = Join-Path $env:OKUREAD_WORK_DIR 'build\msvc-amd'
& "$bin\oku_read_amd_worker.exe" --probe
if ($LASTEXITCODE -ne 0) { throw "AMD probe exited with $LASTEXITCODE" }
& "$bin\oku_read_amd_worker.exe" --offscreen-self-test
if ($LASTEXITCODE -ne 0) { throw "AMD model test exited with $LASTEXITCODE" }
```

The default test selection is window-free. A GPU test skip does not
qualify an adapter. The self-test uses a generated word. Neither the probe
nor the self-test reads the desktop.

For a control build use an x64 developer shell with the same dependencies
and a separate build directory. This keeps the HIP kernels and selects
the regular two-stage detection and recognition policy.

```powershell
$control = Join-Path $env:OKUREAD_WORK_DIR 'build\amd-control'
cmake --preset msvc-amd -B $control "-DOKUREAD_WORK_DIR=$env:OKUREAD_WORK_DIR" -DOKUREAD_AMD_ADAPTIVE_LAYOUT=OFF
cmake --build $control --target oku_read_amd_worker oku_read_amd_accuracy
```

`OKUREAD_AMD_TARGETS` selects a smaller list for development. Leave it
empty and `OKUREAD_AMD_CHECK_LDS` on for the portable layout. The compiler
checks code object identity, required entry points, arithmetic instructions
and shared memory ordering before embedding any of the new objects.

## Test on a Radeon and release without one

`qualification.json` records the last AMD worker that passed on a Radeon. It
holds the SHA-256 of every source that runs on the card or drives it, the
worker's build settings, the four weight files, the tests and the cards. The
packagers and the release gate compare the sources with it.

- If nothing in the list changed, any PC can build and publish the packages.
  It needs no Radeon. This covers changes to the TensorRT, Vulkan and CPU
  workers, the app, the installer and the shared text rules, which run on the
  CPU the same way in every worker.
- If something in the list changed, packaging stops and names the files.
  Test on a Radeon first and save the new record.

`src/gpu`, `src/directml/context.cpp`, `src/directml/win_capture.cpp` and
`tools/directml/worker_main.cpp` are also part of the DirectML worker. A change
there needs both tests.

Check it at any time, on any system:

```powershell
python -B tools/amd/qualification.py check
```

To save a new record, build `msvc-amd` and run its tests on a PC with a
Radeon. Compare generated pages too (see below). Judge them by wrong words,
exact labels and reading order.

```powershell
.\tools\build.ps1 -Preset msvc-amd
ctest --test-dir $bin -R '^amd_' --output-junit "$scratch\radeon.xml"
python -B tools/amd/qualification.py record --build $bin --results "$scratch\radeon.xml" `
  --card 'AMD Radeon RX 6400' --target gfx1034 --driver 32.0.21045.35002
```

A skipped or failed test stops the record. A second card with the same worker
is added to the first. Commit `qualification.json` with the change.

## Private Windows folder

For a local test outside the development tree, build a fresh installed
layout. This removes the generated-frame worker switches. Use the same
developer shell and staged inputs as above.

```powershell
$layout = Join-Path $env:OKUREAD_WORK_DIR 'build\amd-layout'
cmake --preset msvc-amd -B $layout "-DOKUREAD_WORK_DIR=$env:OKUREAD_WORK_DIR" -DOKUREAD_INSTALLED_LAYOUT=ON -DOKUREAD_BUILD_TESTS=OFF -DOKUREAD_BUILD_INSTALLER=OFF
cmake --build $layout --target oku_read_shipping
```

Keep the following together in a new private folder on the project drive.

- Include `oku_read.exe`, `oku_read_document.exe`, `oku_read_snapshot_decoder.exe`
  and the four `oku_read_{amd,directml,vulkan,cpu}_worker.exe` programs.
- Copy the complete staged `models` and `licenses` trees, including the HIP
  weights, the shared dictionary, all fallback models and runtime notices.
- Include `DirectML.dll`, `onnxruntime.dll` and `onnxruntime_providers_shared.dll`.
  Keep the display driver and its HIP runtime system-provided.
- Check the imports of every executable and DLL, including transitive
  dependencies. Use the matching licensed x64 Visual C++ redistributable.
  App-local builds may need `msvcp140.dll`, `msvcp140_1.dll`,
  `msvcp140_atomic_wait.dll`, `vcruntime140.dll`, `vcruntime140_1.dll` and
  `vcomp140.dll` for OpenMP builds. Include the applicable notices.

Verify the model digests against the build, inventory the files and run the
probe and self-test from the staged folder. The
[packagers](../../installer/README.md) do these checks for the MSI and the ZIP.
Keep benchmarks and test tools outside this folder.

## What runs on the GPU

D3D11 copies the capture texture into an owned GPU resource. D3D12
imports it and packs pixels into a buffer. The worker waits for the
producing queue before releasing the frame. Compute shaders normalize
detector inputs, rectify crops and reduce detector maps. HIP imports the
D3D12 tensors and executes both detector and recognizer networks using
half storage and float accumulation. The CPU receives bounded geometry,
class IDs and probability summaries for grouping and text decoding.
Each read releases its image resources. With at least 1536 MiB of batch
budget, a resident worker can keep up to 128 MiB of cleared scratch.
On an accepted adaptive page it can also keep one input and output pair
bounded by a 960 × 960 detector tile. Startup tests that HIP can clear
both shared buffers and that Direct3D reads back all zeros. Before reuse,
the worker clears the entire allocations on the same stream and waits
for completion. Cancellation discards the allocations. A cleanup failure
retires the session. No source texture or OCR result enters this pool.

On RDNA 2 the Medium recognizer runs its wide 1×1 projections with signed
8-bit weights and rows. The worker converts the verified half-precision
filters once, in its own device memory. Every output has a weight scale and
every row its own scale and center. Rounding a filter shifts its output by
about the lost weight times the average input. `rec_means.bin` holds those
averages, measured on generated text, and the conversion moves the shift
into the FP32 bias. Without it the recognizer lost Turkish accents. Startup
checks the packed kernels and this correction with exact known answers.
The other models and all later RDNA targets stay in half precision. INT8
detection merged two columns of a generated page that FP16 reads in order.
INT8 in the Small recognizer saved no measurable time on whole pages.

GPU model release destroys the worker's HIP stream, modules, weights and
buffers. The selected system HIP DLL stays loaded until worker exit.
Unloading and reloading the DLL on each read can accumulate driver memory.
The next request repeats device, shared-buffer and kernel checks against
that library while a separate thread reads the packed models. It verifies
the adapter LUID before using those models. A zero
GPU device count in the release acknowledgement describes model residency.
Driver allocations may still appear in DXGI until the process exits.

The adaptive policy examines
the full-resolution image for candidate text lines and checks them against
a whole-screen Tiny probability map. Privacy masks, a low memory budget
or a native-scale request bypass this route. A disagreement, uncovered
response or uncertain reading returns the whole page to ordinary detection.

Detection tiles skip margins without content. The page scan lists every
visible edge, so it also shows where a page is empty. Each detector tensor
covers the content of its tile and 64 pixels around it, starting at a
multiple of 32 pixels so that text keeps its place on the feature grid.
It does so only when that saves a quarter of a 960-pixel tile or more.
Merging, seams, trial judgements and overflow splits still use the full tile.
A tile without content is dropped. `uniform_tiles_skipped` counts the
dropped tiles of the Medium detector. At least one evaluation remains per
pass.

Content has two meanings. Tiny's tiles, and pages too small to need Tiny,
keep every edge, so a cut never touches a drawing. Medium's tiles on a page
where Tiny found text also leave drawings out. They cover strokes as in
letters, the regions that Tiny found, and very large letters. The scan and
Tiny both miss those at full size, so Tiny also reads a quarter-size copy.

Both detectors scale channels by a mean over the whole map, which a smaller
tile would shift. `channel_mean` adds the omitted cells back by repeating
blank ones inside the margin, at strides up to 16. Pages with privacy masks,
or with more edges than the scan can list, keep full tiles.

The shared decoder adds a space between two characters once the space scores
one percent. On generated pages 808 of 907 such spaces were wrong, more of
them with 8-bit weights. They split letter-spaced words and code, and send
lines to a second reading. `WordSpaces` keeps an added space where a word
meets a number or a capital letter, or where the gap is wider than usual for
its line. It allows for narrow and wide letters. A dropped space that scored
well still asks for the second reading. The TensorRT, DirectML, Vulkan and
CPU workers use the same rule from `src/gpu/word_spaces.hpp`.

After a page leaves the fast route, Medium first reads it at the original
resolution when no privacy mask applies and Tiny saw at least one region
that can judge the result. The native-scale trial compares its labels with
the Tiny regions and rereads the misses close up. The trial holds with up to
16 misses if each fits the reread sheet whole, whatever their share of the
page. Otherwise, the worker reads the page at double scale.

For accepted horizontal lines, a failed word-color estimate can retry
with denser samples. Both halves must agree on the ink color. Where the
recognized page uses dotted and dotless forms of I, Medium can recheck
up to 16 initial lowercase forms in separate rows. A second reading must
agree on all remaining tokens and pass the normal confidence checks.
On a page without rotated retries, a late first symbol or an uncertain
multibyte initial can trigger two more Medium readings of a line, one
at the original size and one slightly inset. This check is limited to
eight lines. Both readings must agree on every symbol, including spaces.
The worker accepts only one added letter or digit in the original blank
interval, or a more confident case variant of the same letter. It takes
a complete model reading and keeps the original line bounds.
Changing layout, crop sampling or batching can change recognized text
and word coordinates.

## Compare generated pages

```powershell
foreach ($target in 'oku_read_amd_accuracy','oku_read_directml_accuracy','oku_read_amd_inference') {
    .\tools\build.ps1 -Preset msvc-amd -SkipTests -BenchmarkTarget $target
}
python -B tools/bench/amd_compare.py --baseline "$bin\oku_read_directml_accuracy.exe" --candidate "$bin\oku_read_amd_accuracy.exe" --suite screens --rounds 4 --timing-runs 5
python -B tools/bench/amd_compare.py --baseline-kind amd --baseline "$control\oku_read_amd_accuracy.exe" --candidate "$bin\oku_read_amd_accuracy.exe" --suite desktop --rounds 2 --timing-runs 5
python -B tools/bench/amd_numerics.py --runner "$bin\oku_read_amd_inference.exe" --thorough --repeats 3 --check-compact
python -B tools/bench/amd_numerics.py --runner "$bin\oku_read_amd_inference.exe" --thorough --check-compact --int8 --model rec
```

The last command applies to RDNA 2. It checks the packed recognizer that the
worker uses. A few borderline CTC steps can differ from the FP32 reference,
but the decoded text of every fixture must match.

`tools/amd/calibrate.py` regenerates `rec_means.bin` from generated text. It
is only needed when the pinned Medium recognizer or its lowering changes.
Preparation rejects means that belong to a different model.

Use matching generated inputs and preserve the model pins, executable
hashes, driver, adapter identity, run order and sample counts. The paired
tool reports first reads, setup and subsequent reads separately. It times
analysis through Read document creation with pixels already uploaded.
It excludes capture, transport and UI. The `same_document` results require
retained models and identical UTF-16, including line breaks. The `matched`
subset also requires comparable, equal counts of detector tiles and active
recognizer rows. Packed rows may hold several labels. Current workers
report inputs by model in the order Medium detector, Medium recognizer,
Tiny detector and Small recognizer. Earlier portable totals can omit the
Tiny proposal pass. Equal counts do not establish identical internal work.
Treat a changed work count or document as a policy comparison.
Review lost labels and false alarms as
well as total error rates. A tensor check, graph replay or generated page
cannot establish live capture latency or assistive technology behavior.
