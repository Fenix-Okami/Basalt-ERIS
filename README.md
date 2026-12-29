# Basalt-ERIS

<img src="serve/web/mark.svg" width="64" alt="" align="right">

Basalt-ERIS is an experimental fork of [Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada). It tests whether the Ryzen 9 9950X3D's **3D V-Cache** can speed up local inference when some expert weights stay in system RAM.

![ERIS in a Fractal Torrent case, with its RTX 4090, Ryzen processor, four DDR5 modules and M.2 SSD](docs/assets/eris-hardware.png)

**ERIS** · RTX 4090 24 GB · Ryzen 9 9950X3D · 192 GB DDR5 (4 × 48 GB at 4,200 MT/s) · Samsung 990 PRO 4 TB

## Mistral 5 Nano on ERIS

Use the [ERIS profile](docs/configuration/eris-mistral5.json) for Mistral 5 Nano Preview MXFP4 at 256K. Across four fresh starts, the built-in CLI benchmark averaged **165.3 tokens/s on conversation** and **171.2 on prose** with short prompts. Reusing a 131,072-token checkpoint cut late-edit prompt time from 30.25 to 14.68 seconds.

[Benchmark results and settings](docs/eris-mistral5-256k.md) · [Long-context tests](docs/eris.md#live-server-results) · [Quality checks](docs/precision/mistral5.md#int8-prompt-products-on-ada)

## Does 3D V-Cache help?

[AMD stacks 64 MiB of cache](https://www.amd.com/en/products/processors/technologies/3d-v-cache.html) under one eight-core chiplet. Those cores share 96 MiB of L3. The other eight share 32 MiB. Reusing expert weights in L3 can save trips to system RAM.

We [tested short prompts at 128K capacity](docs/eris.md#3d-v-cache-and-expert-traffic-on-short-prompts) with CPU work pinned to the eight cores sharing 96 MiB of L3. Each test had its own automatic baseline.

- Two threads per core raised throughput **3.5%**, from 161.3 to 166.9 tokens/s.
- One thread per core lowered throughput **1.4%**, from 164.2 to 162.0 tokens/s.

Scheduling changed too, so the benefit of the extra cache alone remains an open question. ERIS keeps automatic placement at 256K.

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
