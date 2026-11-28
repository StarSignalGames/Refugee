# Refugee Ruby bridge

A small DLL (`refugee_ruby.dll`) that embeds Ruby behind a plain C interface. The engine loads it
at run time (`RubyBridge` in `RefugeeEngine/src/scripting.rs`), so the engine itself stays on the
MSVC toolchain.

It is built with the GNU toolchain, because RubyInstaller's Ruby links with MinGW. It is its own
Cargo workspace, so the main workspace build does not include it.

## Build

Needs the GNU target (`rustup target add x86_64-pc-windows-gnu`) and RubyInstaller's Ruby with the
DevKit (`C:\Ruby40-x64`). From this folder:

```powershell
$env:PATH = "C:\Ruby40-x64\bin;" + $env:PATH
cargo build --release --target x86_64-pc-windows-gnu
```

`.cargo/config.toml` points the GNU linker at the DevKit's `gcc.exe` and Ruby's import library at
`C:\Ruby40-x64\lib`. Change those paths if Ruby is installed elsewhere.

Then copy the DLL to where the engine looks for it (the lab uses `RefugeeLab/assets/ruby/`):

```powershell
Copy-Item target\x86_64-pc-windows-gnu\release\refugee_ruby.dll ..\RefugeeLab\assets\ruby\
```

## Shipping

Run `ship_ruby.ps1` with the game's output folder as `-Destination`. It creates `ruby\` beside the
game's exe, with the bridge, the scripts, and a copy of Ruby's runtime. Players then need no Ruby
install. Ruby's DLL needs its `ruby_builtin_dlls` folder beside it (the script copies it): copying
the DLL alone fails to load with error 14001.

## What the DLL needs at run time

- `x64-ucrt-ruby400.dll` (Ruby's own DLL), found beside it or on the PATH.
- Ruby's standard library, found relative to that DLL, as RubyInstaller lays it out.
- Windows system DLLs only. No MinGW runtime is needed.

## Interface

See the header comment in `src/lib.rs`: `refugee_ruby_init`, `refugee_ruby_eval`,
`refugee_ruby_shutdown`. Scripts can call `Refugee.log(text)`; `puts` and `print` are routed there
as well.
