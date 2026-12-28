# Basalt-ERIS

<img src="serve/web/mark.svg" width="64" alt="" align="right">

Basalt-ERIS tunes [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) for long conversations on one Windows 11 workstation. It aims to process large prompts and edits faster while preserving answer quality.

![ERIS in a Fractal Torrent case, with its RTX 4090, Ryzen processor, four DDR5 modules and M.2 SSD](docs/assets/eris-hardware.png)

**ERIS** · RTX 4090 24 GB · Ryzen 9 9950X3D · 192 GB DDR5 (4 × 48 GB at 4,200 MT/s) · Samsung 990 PRO 4 TB

## Mistral 5 Nano on ERIS

With a 256K context limit, reusing the first 131,072 tokens cut average prompt processing time after a late edit from **30.25 s to 14.68 s**. On the 9,757-token history-of-the-universe prompt, ERIS generated **165.7 tokens/s** on average. [Benchmarks and trade-offs](docs/eris.md) · [Quality checks](docs/precision/mistral5.md#int8-prompt-products-on-ada)

## Inside the Ryzen 9 9950X3D

[AMD stacks 64 MiB of cache](https://www.amd.com/en/products/processors/technologies/3d-v-cache.html) under one eight-core chiplet. Those cores share 96 MiB of L3. The other eight share 32 MiB. When the CPU handles experts outside VRAM, reusing weights in L3 can save trips to system RAM. [CPU placement tests](docs/eris.md#3d-v-cache-and-expert-traffic-on-short-prompts)

[![Ryzen 9 9950X3D diagram. The 64 MiB layer under one chiplet adds to its built-in 32 MiB of L3. Both chiplets connect to the I/O die.](docs/assets/eris-vcache.svg)](docs/assets/eris-vcache.svg)

## Run on Windows

[Build for Ada](docs/windows-build.md), then [configure a local model](docs/configuration/index.md) in `basalt_config.json`. Start the server from the repository root in PowerShell.

```powershell
$cfg = 'basalt_config.json'
.\bin\basalt.exe doctor --config $cfg
.\bin\basalt.exe serve --config $cfg
```

Open the [web console](http://127.0.0.1:8080/) on the default port.

[Mistral 5 Nano](docs/models/mistral5.md) · [Muse Glimmer 1.5](docs/models/museglimmer.md) · [Basalt-Ada reference](docs/basalt-ada.md) · [Credits](docs/basalt-ada.md#credits) · [MIT license](LICENSE)
