#!/bin/sh
# Builds BOJE for different processors, into the folder dist. Needs Rust (https://rustup.rs); on
# Windows run it in Git Bash. All builds search alike, they only differ in speed.
#     sh build_all.sh                 all four
#     sh build_all.sh avx2 avx512     only these
set -e
cd "$(dirname "$0")"
version=$(sed -n 's/^version = "\([0-9]*\).*/\1/p' Cargo.toml)
case "$(uname -s)" in
    # On Windows the C runtime goes into the program too, so that it starts on every computer.
    MINGW* | MSYS* | CYGWIN*) end=.exe also="-C target-feature=+crt-static" ;;
    *) end= also= ;;
esac
mkdir -p dist
for name in ${*:-x86-64 avx2 avx512f avx512}; do
    case $name in
        x86-64) flags="-C target-cpu=x86-64" ;;      # every 64-bit PC
        avx2) flags="-C target-cpu=x86-64-v3" ;;     # AVX2 and BMI2
        avx512f) flags="-C target-cpu=x86-64-v4" ;;  # the first processors with AVX-512
        avx512) flags="-C target-cpu=x86-64-v4 -C target-feature=+avx512vnni,+avx512vbmi,+avx512vbmi2,+avx512bitalg,+avx512vpopcntdq,+gfni" ;;
        *) echo "unknown build: $name"; exit 1 ;;
    esac
    # A folder for each, or one build could be taken for another.
    folder="${CARGO_TARGET_DIR:-target}/$name"
    RUSTFLAGS="$flags $also" cargo build --release --target-dir "$folder"
    cp "$folder/release/BOJE$end" "dist/BOJE-$version-$name$end"
    echo "dist/BOJE-$version-$name$end"
done
