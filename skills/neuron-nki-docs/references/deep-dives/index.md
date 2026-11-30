# NKI Deep Dives

This section provides in-depth technical documentation and guides for advanced users of the Neuron Kernel Interface (NKI). These deep dives offer detailed explanations of NKI concepts, programming patterns, and best practices to help you maximize the performance and capabilities of your NKI code on AWS Neuron devices.

## Optimizing a NKI Kernel

- **[NKI Performance Optimizations](nki_perf_guide.md#nki-performance-optimizations)**

## Advanced NKI Programming

- **[MXFP4/8 Matrix Multiplication Guide](mxfp-matmul.md)** — Perform matrix multiplication using MXFP8 data types in NKI kernels, including data layout, quantization, and tiling strategies.
- **[NKI Compiler](nki-compiler.md#about-the-nki-compiler)** — Learn about the NKI Compiler.
- **[NKI Loops](nki-loops.md#nki-loops)** — Learn about different types of loop constructs in NKI.
- **[Descriptor Generation Engine (DGE)](nki-dge.md#descriptor-generation-engine-dge-reference)** — Control how DMA descriptors are generated: pre-computed, software (GpSimd), or hardware DGE.
- **[DMA Bandwidth Guide](nki-dma-bandwidth-guide.md#guideline-to-avoid-under-utilizing-dma-bandwidth)** — Guidelines for maximizing DMA bandwidth with large contiguous payloads.
- **[NKI Scalar Values](nki-scalar.md#nki-scalar-values)** — Read integers on device with nki.isa.scalar_load, and use them as dynamic offsets and loop bounds.
- **[NKI Access Patterns](nki-aps.md#nki-access-patterns)** — Learn about Access Patterns (AP) to directly specify how the Trainium hardware accesses tensors.
- **[NKI Tensor Indirection](nki-tensor-indirection.md#nki-tensor-indirection)** — Gather or scatter columns of an on-chip tensor inside one compute instruction, at offsets read at run time.
- **[NKI Compile Configuration](nki-compile-config.md#nki-compile-configuration)** — Per-kernel compile options in CompileConfig: when to enable each one and what it costs.

## Additional NKI Information
