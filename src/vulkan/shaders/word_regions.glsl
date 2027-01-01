// Joins neighbours into regions. Each entry from block_base on holds the index
// of an earlier entry of its region in its low 16 bits. The first one is the
// root and holds its own index.
uint block_root(uint i)
{
    for (;;) {
        uint next = scratch[i] & 0xffffu;
        uint root = next + uint(block_base);
        if (root == i) return i;
        uint ahead = scratch[root] & 0xffffu;
        if (ahead < next) atomicMin(scratch[i], ahead);
        i = root;
    }
}
void join_blocks(int a, int b)
{
    uint first = block_root(uint(block_base + a)), second = block_root(uint(block_base + b));
    while (first != second) {
        uint high = max(first, second), low = min(first, second);
        uint seen = atomicCompSwap(scratch[high], high - uint(block_base), low - uint(block_base));
        if (seen == high - uint(block_base)) return;
        // Another lane moved this root first. Go on from its new parent.
        first = block_root(seen + uint(block_base));
        second = block_root(low);
    }
}
