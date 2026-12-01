# gtrax

Grey-scale random walks on 2D images and 3D volumes, for tortuosity from a scan without segmenting it.

This is the engine behind [gtrax](https://modlit.io/gtrax/), which runs in the browser as WebAssembly, with nothing to install. The write-up is at [modlit.io/projects/gtrax](https://modlit.io/projects/gtrax/): *256 Shades of Grey, tortuosity from a scan with no segmentation*.

Rebuilt from [pytrax](https://github.com/PMEAL/pytrax).

## How it's checked

Checked against pytrax: on black-and-white images, tortuosity along every axis within 1% of pytrax 0.1.2. The scripts in `reference/` reproduce the comparison.

## Build

You need Rust (via [rustup](https://rustup.rs)) and the WebAssembly target:

```
rustup target add wasm32-unknown-unknown
cargo test --release
cargo build --release --target wasm32-unknown-unknown
```

The engine is then `target/wasm32-unknown-unknown/release/gtrax.wasm`, the file the page loads.

## Licence

MIT, see [LICENSE](LICENSE). Parts are ported from pytrax (MIT); their notices are in [THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES).
