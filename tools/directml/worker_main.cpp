// ORP3 worker. Only the read command can start a capture session.
// GPU workers never map capture pixels. Only the CPU build enables readback.
#include "accelerator.hpp"
#include "ocr_pipeline.hpp"
#ifdef OKUREAD_USE_CPU
#include "capture.hpp"
#include <psapi.h>
#else
#include "win_capture.hpp"
#endif
#include "monitor_inventory.hpp"
#include "read_failure.hpp"
#include "worker_channel.hpp"
#include "worker_snapshot_wire.hpp"
#include <okuread/ocr/install_paths.hpp>
#include <okuread/ocr/verified_file.hpp>
#include <dxgi1_6.h>
#include <winrt/base.h>
#include <bit>
#include <chrono>
#include <memory>
#include <optional>

namespace {
using namespace okuread;
using namespace okuread::prototype;
#ifdef OKUREAD_USE_CPU
using namespace okuread::cpu;
using WinCaptureTiming = cpu::CopyTiming;
constexpr char analysis_failure[]="CPU OCR failed.";
constexpr char preparation_failure[]="CPU models could not be loaded.";
constexpr char prepared[]="CPU models are ready. Capture and OCR are stopped.";
#else
using namespace okuread::directml;
#ifdef OKUREAD_USE_AMD
constexpr char analysis_failure[]="AMD HIP OCR failed.";
#else
constexpr char analysis_failure[]="DirectML OCR failed.";
#endif
constexpr auto preparation_failure=worker_message::gpu_unavailable;
constexpr char prepared[]="GPU models are ready. Capture and OCR are stopped.";
#endif
using namespace okuread::gpu_ocr;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

OcrPipelineConfig verified_config() {
    const auto root = installation::module_directory()/L"models";
    OcrPipelineConfig config;
#ifdef OKUREAD_USE_CPU
    config.detector=root/L"det/medium/inference.onnx";
    config.tiny_detector=root/L"det/tiny/inference.onnx";
    config.recognizer=root/L"rec/medium/inference.onnx";
    config.small_recognizer=root/L"rec/small/inference.onnx";
#elif defined(OKUREAD_USE_AMD)
    config.detector=root/L"amd/det.bin";
    config.tiny_detector=root/L"amd/det_tiny.bin";
    config.recognizer=root/L"amd/rec.bin";
    config.small_recognizer=root/L"amd/rec_small.bin";
#else
    config.detector=root/L"directml/det.onnx";
    config.tiny_detector=root/L"directml/det-tiny.onnx";
    config.recognizer=root/L"directml/rec.onnx";
    config.small_recognizer=root/L"directml/rec-small.onnx";
#endif
    config.dictionary=root/L"rec/medium/dictionary.bin";
    for (const auto* path : {&config.detector,&config.tiny_detector,&config.recognizer,&config.small_recognizer,
                             &config.dictionary})
        installation::ordinary_path(*path);
    return config;
}

#if defined(OKUREAD_USE_CPU) || defined(OKUREAD_USE_AMD)
#ifdef OKUREAD_USE_AMD
// One choice for the whole process, from its command line.
auto adapters=amd::Selection::Adapters::automatic;
#endif
// A fixed synthetic word exercises the complete installed model set without
// capture, external fixture files or a desktop.
#ifdef OKUREAD_USE_AMD
bool offscreen_test(amd::Runtime::Library library = {}, std::uint64_t expected_luid = 0) {
#else
bool offscreen_test() {
#endif
    constexpr int width=256,height=96;
    constexpr unsigned glyphs[][7]={{30,17,17,30,20,18,17},{31,16,16,30,16,16,31},
                                     {14,17,17,31,17,17,17},{30,17,17,17,17,17,30}};
    std::vector<std::uint8_t> pixels(width*height*4,255);
    for(int letter=0;letter<4;++letter)for(int y=0;y<42;++y)for(int x=0;x<30;++x) {
        if(glyphs[letter][y/6] & (16u>>(x/6))) {
            const auto pos=4*((24+y)*width+48+36*letter+x);
            pixels[pos]=pixels[pos+1]=pixels[pos+2]=0;
        }
    }
#ifdef OKUREAD_USE_AMD
    auto adapter = amd::Session::probe(std::move(library), adapters);
    if (expected_luid && adapter.selected().runtime.info().luid != expected_luid) return false;
    OcrPipeline pipeline(verified_config(), std::move(adapter));
#else
    OcrPipeline pipeline(verified_config());
#endif
    const auto page=pipeline.analyze_bgra(pixels,width,height);
    for(const auto& word:page.words)if(word.text=="READ")return true;
    return false;
}
#endif

#ifdef OKUREAD_USE_CPU
struct Runtime {
    OcrPipeline pipeline;
    cpu::Capture capture;
    explicit Runtime(const OcrPipelineConfig& config) : pipeline(config), capture(pipeline.context()) {}
    void release_capture() noexcept {}
};

bool can_retain(OcrPipeline&, const Commands& commands) noexcept {
    return commands.keep_memory;
}

// ORP3 caps this diagnostic at 512 MiB. Include runtime and private
// allocator overhead in the estimate while CPU models are loaded.
std::uint64_t private_bytes() noexcept {
    PROCESS_MEMORY_COUNTERS_EX info{};
    if (!GetProcessMemoryInfo(GetCurrentProcess(),reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&info),sizeof(info)))
        return 0;
    return (std::min<std::uint64_t>)(info.PrivateUsage,512ULL*1024*1024);
}
bool probe() { return cpu::Engine::supported() && cpu::Capture::supported(); }
#else
#ifdef OKUREAD_USE_AMD
bool probe(amd::Selection* checked = nullptr) {
    try {
        auto adapter = amd::Session::probe({},adapters);
        // Only these chips have been tested. Any other Radeon must first read
        // the test word, so that a wrong result selects another worker.
        const auto& runtime = adapter.selected().runtime;
        // Settings only asks about capability. Run model inference on
        // worker startup, before readiness, on that same adapter.
        if (checked && runtime.info().architecture != "gfx1034" &&
            !offscreen_test(runtime.driver_library(), runtime.info().luid))
            throw amd::NoDeviceError("This Radeon could not read the test word.");
        if (checked) *checked = std::move(adapter);
        return true;
    } catch (const std::exception& error) {
        // No command or model was consumed. Only this pre-ready probe may
        // signal the broker to select the next available device worker.
        std::fprintf(stderr,"AMD HIP unavailable: %s\n",error.what());
        return false;
    }
}
#else
bool probe() { Context device(Engine::supports_fp16); return true; }
#endif
#ifndef OKUREAD_INSTALLED_LAYOUT
winrt::com_ptr<IDXGIAdapter3> adapter_for(const DeviceInfo& info) {
    winrt::com_ptr<IDXGIFactory4> factory;
    winrt::check_hresult(CreateDXGIFactory1(__uuidof(IDXGIFactory4),factory.put_void()));
    winrt::com_ptr<IDXGIAdapter3> adapter;
    winrt::check_hresult(factory->EnumAdapterByLuid(info.adapter_luid,
                                                   __uuidof(IDXGIAdapter3),adapter.put_void()));
    return adapter;
}
#endif

// Query process usage, including allocator pools retained after a read.
// Unavailable accounting disallows residency, never a one-shot read.
bool can_retain(OcrPipeline& pipeline, const Commands& commands) noexcept {
    if (!commands.keep) return false;
    pipeline.set_budget(commands.budget_mib.load());
    return pipeline.trim_to_budget();
}

// Declaration order keeps every capture resource inside the device lifetime.
// One command loop owns both users of the compute queue.
struct Runtime {
    OcrPipeline pipeline;
    WinCapturer capture;
#ifdef OKUREAD_USE_AMD
    Runtime(const OcrPipelineConfig& config, amd::Selection checked, OcrPipeline::ModelReads reads)
        : pipeline(config, std::move(checked), std::move(reads)), capture(pipeline.context()) {}
#else
    explicit Runtime(const OcrPipelineConfig& config) : pipeline(config), capture(pipeline.context()) {}
#endif
    void release_capture() noexcept { capture.release_cached_storage(); }
};
#endif

struct Screens {
#ifndef OKUREAD_INSTALLED_LAYOUT
    std::optional<std::filesystem::path> fixture;
    bool serial{};
#endif
    std::vector<Monitor> inventory() const {
#ifndef OKUREAD_INSTALLED_LAYOUT
        if (fixture) {
            Monitor left{},right{};
            left.desktop={-640,0,640,192};
            right.desktop={0,0,640,192};
            return {left,right};
        }
#endif
        return monitor_inventory();
    }

    Buffer read(Runtime& runtime, const Monitor& monitor, WinCaptureTiming& timing,
                const std::function<bool()>& cancelled) const {
        const auto [x,y,width,height]=monitor.desktop;
#ifndef OKUREAD_INSTALLED_LAYOUT
        if (fixture) {
            // Generated BGRA test. No monitor lookup, capture item or session.
            const auto size=static_cast<std::size_t>(width)*height*4;
            const auto pixels=read_verified(*fixture,size);
            if (pixels.bytes.size()!=size) throw std::runtime_error("Invalid fixture size.");
#ifdef OKUREAD_USE_CPU
            return runtime.capture.generated(pixels.bytes.data(),width,height,timing);
#else
            auto adapter=adapter_for(runtime.pipeline.compute_device());
            winrt::com_ptr<ID3D11Device> device;
            winrt::check_hresult(D3D11CreateDevice(adapter.get(),D3D_DRIVER_TYPE_UNKNOWN,nullptr,
                D3D11_CREATE_DEVICE_BGRA_SUPPORT,nullptr,0,D3D11_SDK_VERSION,device.put(),nullptr,nullptr));
            D3D11_TEXTURE2D_DESC desc{};
            desc.Width=width;
            desc.Height=height;
            desc.MipLevels=desc.ArraySize=desc.SampleDesc.Count=1;
            desc.Format=DXGI_FORMAT_B8G8R8A8_UNORM;
            desc.BindFlags=D3D11_BIND_SHADER_RESOURCE;
            D3D11_SUBRESOURCE_DATA data{pixels.bytes.data(),static_cast<UINT>(width*4),0};
            winrt::com_ptr<ID3D11Texture2D> texture;
            winrt::check_hresult(device->CreateTexture2D(&desc,&data,texture.put()));
            return runtime.capture.import_texture(texture.get(),&timing);
#endif
        }
#endif
        if (!monitor.handle) throw std::runtime_error(worker_message::display_configuration_changed);
#ifdef OKUREAD_USE_CPU
        return runtime.capture.read(monitor.handle,width,height,timing,cancelled);
#else
        return runtime.capture.capture_monitor(monitor.handle,width,height,&timing,cancelled);
#endif
    }
};

int serve(const Screens& screens) {
#ifdef OKUREAD_USE_CPU
    (void)SetPriorityClass(GetCurrentProcess(),BELOW_NORMAL_PRIORITY_CLASS);
#endif
    winrt::init_apartment(winrt::apartment_type::multi_threaded);
    // Only query capabilities here. No model load, frame pool or session
    // before a command. A decline is terminal before ORP3 readiness.
#if defined(OKUREAD_USE_CPU) && !defined(OKUREAD_INSTALLED_LAYOUT)
    if (!screens.fixture)
#endif
#ifdef OKUREAD_USE_AMD
    // The initial probe can serve the first request. Keep only the HIP DLL
    // across model releases. Repeated DLL unloads can accumulate driver
    // memory until process exit, even after all our GPU objects are gone.
    amd::Runtime::Library hip_library;
    std::optional<amd::Selection> checked{std::in_place};
    if (!probe(&*checked)) return accelerator::unavailable;
    hip_library=checked->selected().runtime.driver_library();
    const auto verified_luid=checked->selected().runtime.info().luid;
#else
    if (!probe()) return accelerator::unavailable;
#endif
    Channel channel;
    Commands commands;
    CommandReader input(commands);
    std::unique_ptr<Runtime> runtime;
    channel.message(ipc::Kind::ready,{},"Ready. Capture and OCR are stopped.");
    while (!commands.quit) {
        ipc::Command command;
        std::uint64_t generation{};
        {
            std::unique_lock lock(commands.mutex);
            commands.cv.wait(lock,[&]{
                return commands.quit || commands.pending || commands.reconfigure ||
                       commands.purge || commands.release_targets;
            });
            if (commands.quit) break;
            commands.release_targets=false; // No pixel storage survives a read.
            commands.purge=false;
            if (commands.reconfigure) {
                commands.reconfigure=false;
                if (runtime && !can_retain(runtime->pipeline,commands)) runtime.reset();
                const auto token=commands.residency_token;
#ifdef OKUREAD_USE_AMD
                // A release request can arrive before the first model load.
                if (token.request && !commands.keep) checked.reset();
#endif
                if (!token.session && token.request) {
#ifdef OKUREAD_USE_CPU
                    const ipc::ResidencyState state{runtime?private_bytes():0,0,commands.keep_memory.load()};
#else
                    const ipc::ResidencyState state{0,runtime?1U:0U,commands.keep_memory.load()};
#endif
                    channel.send(ipc::Kind::residency_state,state.encode_for(token));
                }
            }
            if (!commands.pending) continue;
            command=*commands.pending;
            commands.pending.reset();
            generation=commands.generation;
        }
        if(command.kind==ipc::Kind::cancel) {
            channel.message(ipc::Kind::cancelled,command.token,"Request cancelled.");
            continue;
        }
        const auto cancelled=[&]{return commands.quit || commands.generation!=generation;};
        const auto token=command.token;
        if (command.kind==ipc::Kind::preload && command.parameter==0xf100) {
            channel.message(ipc::Kind::status,token,"Private wake drained.");
            continue;
        }
        const char* failure=preparation_failure;
        bool can_reuse=false;
        ipc::WorkerTiming timing;
        try {
            const auto begin=Clock::now();
            if (!runtime) {
                failure=worker_message::model_changed;
                auto config=verified_config();
#if defined(OKUREAD_USE_CPU) && !defined(OKUREAD_INSTALLED_LAYOUT)
                if (screens.serial) config.threads=1;
#endif
                failure=preparation_failure;
#ifdef OKUREAD_USE_AMD
                // Revalidate after eviction. Do not silently select another
                // adapter or decline a command already accepted by ORP3.
                std::future<OcrPipeline::ModelReads> reloading;
                if (!checked) reloading=OcrPipeline::ModelReads::during_probe(config);
                auto adapter=checked ? std::move(*checked) : amd::Session::probe(hip_library,adapters);
                checked.reset();
                if (adapter.selected().runtime.info().luid!=verified_luid)
                    throw amd::NoDeviceError("The verified AMD adapter changed.");
                auto inputs=reloading.valid() ? reloading.get() : OcrPipeline::ModelReads(config);
                runtime=std::make_unique<Runtime>(config,std::move(adapter),std::move(inputs));
#else
                runtime=std::make_unique<Runtime>(config);
#endif
            }
#ifndef OKUREAD_USE_CPU
            runtime->pipeline.set_budget(commands.budget_mib.load());
#endif
            timing.milliseconds[ipc::WorkerTiming::models]=elapsed(begin);
            if (cancelled()) throw OcrCancelled();
            if (command.kind==ipc::Kind::preload || command.kind==ipc::Kind::prepare) {
#ifndef OKUREAD_USE_CPU
                failure=worker_message::display_configuration_changed;
                const auto monitors=screens.inventory();
                failure=worker_message::gpu_unavailable;
                for (const auto& monitor : monitors) {
                    if (cancelled()) throw OcrCancelled();
                    runtime->pipeline.prepare_screen(monitor.desktop.width,monitor.desktop.height);
                }
#endif
                if (cancelled()) throw OcrCancelled();
                if (!can_retain(runtime->pipeline,commands)) {
                    runtime.reset();
#ifdef OKUREAD_USE_CPU
                    channel.message(ipc::Kind::failure,token,preparation_failure);
#else
                    channel.message(ipc::Kind::failure,token,worker_message::gpu_memory_low);
#endif
                } else {
                    channel.message(ipc::Kind::prepared,token,prepared);
                }
                continue;
            }
            if (command.kind!=ipc::Kind::read || !token.session || !token.request ||
                command.foreground || (command.parameter & ~3U)) return 2;
            failure=worker_message::display_configuration_changed;
            const auto before=Clock::now();
            const auto monitors=screens.inventory();
            timing.milliseconds[ipc::WorkerTiming::inventory]=elapsed(before);
            timing.monitors=static_cast<unsigned>(monitors.size());
#ifndef OKUREAD_USE_CPU
            const auto luid=std::bit_cast<std::uint64_t>(runtime->pipeline.compute_device().adapter_luid);
            timing.add_frame_adapter(luid);
#endif
            std::vector<WorkerSnapshotPage> pages;
            WorkerSnapshotMetrics metrics{};
            for (const auto& monitor : monitors) {
                if (cancelled()) break;
#ifndef OKUREAD_USE_CPU
                if (!monitor.paths.empty() && std::none_of(monitor.paths.begin(),monitor.paths.end(),
                        [&](const auto& path){return path.source==luid;})) ++timing.hybrid_monitors;
#endif
                failure=worker_message::capture_unavailable;
                const auto start=Clock::now();
                WinCaptureTiming copy{};
                const auto pixels=screens.read(*runtime,monitor,copy,cancelled);
#ifdef OKUREAD_USE_AMD
                // The independent D3D12 buffer is complete. Drop the shared
                // capture texture before reading this or the next monitor.
                runtime->release_capture();
#endif
                timing.milliseconds[ipc::WorkerTiming::capture]+=elapsed(start);
#ifdef OKUREAD_USE_CPU
                metrics.copy_bytes+=copy.bytes;
                metrics.copy_receipt_ms+=copy.readback_ms;
                timing.milliseconds[ipc::WorkerTiming::capture_copy]+=copy.readback_ms;
                timing.milliseconds[ipc::WorkerTiming::capture_first_frame]+=copy.capture_ms;
#else
                // D3D11 and D3D12 completion receipts include optional row compaction.
                metrics.copy_bytes+=copy.copy_bytes;
                metrics.copy_receipt_ms+=copy.d3d_copy_ms+copy.dx_copy_ms;
                timing.milliseconds[ipc::WorkerTiming::capture_copy]+=copy.d3d_copy_ms+copy.dx_copy_ms;
                timing.milliseconds[ipc::WorkerTiming::capture_first_frame]+=copy.capture_ms;
                timing.milliseconds[ipc::WorkerTiming::capture_close]+=copy.close_ms;
                timing.milliseconds[ipc::WorkerTiming::capture_device]+=copy.setup_ms+copy.dx_import_ms;
#endif
                if (cancelled()) break;
                failure=analysis_failure;
                const auto analyze=Clock::now();
                auto page=runtime->pipeline.analyze_buffer(pixels,monitor.desktop.width,monitor.desktop.height,{},2,true,cancelled);
                timing.milliseconds[ipc::WorkerTiming::ocr]+=elapsed(analyze);
                timing.detector_calls+=page.detector_calls;
                timing.recognizer_calls+=page.recognizer_calls;
                pages.push_back({monitor.desktop,std::move(page.words)});
            }
            if (cancelled()) throw OcrCancelled();
            failure=worker_message::displays_changed;
            const auto topology=Clock::now();
            if (screens.inventory()!=monitors) { can_reuse=true; throw std::runtime_error(failure); }
            timing.milliseconds[ipc::WorkerTiming::topology]=elapsed(topology);
            failure="Invalid OCR result.";
            const auto encode=Clock::now();
            metrics.elapsed_ms=elapsed(begin);
            const auto result=encode_worker_snapshot_payload(token,pages,metrics);
            timing.milliseconds[ipc::WorkerTiming::encode]=elapsed(encode);
            runtime->release_capture();
            if (!can_retain(runtime->pipeline,commands)) {
                runtime.reset();
                channel.message(ipc::Kind::status,token,ipc::models_released);
            }
            if (cancelled()) throw OcrCancelled();
            if (command.parameter&1U) channel.send(ipc::Kind::metrics,timing.encode_for(token));
            channel.send(ipc::Kind::result,result);
            continue;
#ifdef OKUREAD_USE_AMD
        } catch (const amd::ModelVerificationError&) {
            failure=worker_message::model_changed;
        } catch (const amd::NoDeviceError&) {
            failure=worker_message::gpu_unavailable;
#elif !defined(OKUREAD_USE_CPU)
        } catch (const directml::ModelVerificationError&) {
            failure=worker_message::model_changed;
#endif
#ifdef OKUREAD_USE_CPU
        } catch (const cpu::MissingFrame&) {
            can_reuse=true;
        } catch (const cpu::DisplayChanged&) {
            failure=worker_message::displays_changed;
            can_reuse=true;
#endif
        } catch (const gpu_ocr::ModelVerificationError&) {
            failure=worker_message::model_changed;
        } catch (const OcrCancelled&) {
            can_reuse=true;
#ifndef OKUREAD_USE_CPU
        } catch (const WinCaptureError& error) {
            using Stage=WinCaptureError::Stage;
            const bool waiting=error.stage==Stage::wait_frame || error.stage==Stage::capture_setup;
            if (error.hresult==E_OUTOFMEMORY)
                failure=worker_message::gpu_memory_low;
            else if (error.stage==Stage::topology)
                failure=worker_message::display_configuration_changed;
            else if (!waiting || error.hresult==DXGI_ERROR_DEVICE_REMOVED ||
                     error.hresult==DXGI_ERROR_DEVICE_RESET || error.hresult==DXGI_ERROR_DEVICE_HUNG)
                failure=worker_message::gpu_unavailable;
            else can_reuse=true;
            if (!cancelled() && (command.parameter&1U) && timing.monitors) {
                using T=ipc::WorkerTiming;
                const auto phase=error.stage==Stage::wait_frame ? T::capture_first_frame :
                    error.stage==Stage::close_capture ? T::capture_close :
                    error.stage==Stage::capture_setup || error.stage==Stage::topology ? T::capture_item : T::capture_copy;
                timing.capture_failure_stage=phase-T::capture_item+1;
                timing.capture_hresult=static_cast<unsigned>(FAILED(error.hresult)?error.hresult:E_FAIL);
                channel.send(ipc::Kind::metrics,timing.encode_for(token));
            }
        } catch (const NoDeviceError&) {
            failure=worker_message::gpu_unavailable;
        } catch (const std::bad_alloc&) {
            failure=worker_message::gpu_memory_low;
#endif
        } catch (...) {
            // No paths, vendor error strings or source text cross this boundary.
        }
        if (runtime) runtime->release_capture();
        if (!can_reuse || !runtime || !can_retain(runtime->pipeline,commands)) {
            runtime.reset();
            channel.message(ipc::Kind::status,token,ipc::models_released);
        }
        if (cancelled()) channel.message(ipc::Kind::cancelled,token,"Request cancelled.");
        else channel.message(ipc::Kind::failure,token,failure);
    }
    return 0;
}
}

int wmain(int argc, wchar_t** argv) {
    try {
#ifdef OKUREAD_USE_AMD
        // Settings asks with --probe if this engine can be chosen at all.
        // --chosen follows when it was.
        const bool chosen=argc==4 && std::wstring_view(argv[3])==L"--chosen";
        if (chosen) --argc;
        if (chosen || argc==2) adapters=amd::Selection::Adapters::any;
#endif
#if defined(OKUREAD_USE_CPU) || defined(OKUREAD_USE_AMD)
        if(argc==2 && std::wstring_view(argv[1])==L"--offscreen-self-test")
            return offscreen_test()?0:1;
#endif
        if(argc==2 && std::wstring_view(argv[1])==L"--probe") {
            winrt::init_apartment(winrt::apartment_type::multi_threaded);
            (void)verified_config();
            return probe()?0:accelerator::unavailable;
        }
        if (argc!=3) return 2;
        Screens screens;
#ifndef OKUREAD_INSTALLED_LAYOUT
#ifdef OKUREAD_USE_CPU
        screens.serial=std::wstring_view(argv[1])==L"--generated-bgra-serial";
#endif
        if (screens.serial || std::wstring_view(argv[1])==L"--generated-bgra") {
            screens.fixture=argv[2];
            return serve(screens);
        }
#endif
        if (std::wstring_view(argv[1])!=L"--parent-pid") return 2;
        std::size_t used{};
        if (!std::stoul(argv[2],&used) || used!=wcslen(argv[2])) return 2;
        return serve(screens);
    }
#ifndef OKUREAD_USE_CPU
    catch (const NoDeviceError&) { return accelerator::unavailable; }
#endif
    catch (...) { return 1; }
}
