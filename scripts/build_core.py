"""Build the frozen shared library with a C++17 compiler."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "code/native"
BUILD = ROOT / "build/core"
LIB = BUILD / ("dag_core.dll" if os.name == "nt" else
               "libdag_core.dylib" if sys.platform == "darwin" else "libdag_core.so")


def build(compiler=None, force=False):
    inputs = [SOURCE / "dag_core.cpp", *SOURCE.glob("*.inc")]
    if not force and compiler is None and LIB.exists() and all(
            p.stat().st_mtime <= LIB.stat().st_mtime for p in inputs):
        return LIB
    BUILD.mkdir(parents=True, exist_ok=True)
    vendor_env = os.environ.copy()
    compiler = compiler or os.environ.get("CXX") or next(
        (name for name in ("cl", "g++", "clang++") if shutil.which(name)), None)
    if os.name == "nt" and (compiler is None or Path(compiler).stem == "cl") and not shutil.which("cl"):
        locator = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
        install = subprocess.check_output([str(locator), "-latest", "-products", "*", "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"], text=True).strip()
        setup = Path(install) / "Common7/Tools/VsDevCmd.bat"
        if not setup.exists():
            raise SystemExit("Install the MSVC C++ Build Tools or set CXX to g++ or clang++.")
        env_text = subprocess.check_output(f'call "{setup}" -arch=x64 >nul && set',
                                           shell=True, text=True, errors="replace")
        vendor_env.update(line.split("=", 1) for line in env_text.splitlines() if "=" in line and not line.startswith("="))
        compiler = "cl"
    if not compiler:
        raise SystemExit("Set CXX to a C++17 compiler (g++, clang++ or cl).")
    if Path(compiler).stem.lower() == "cl":
        executable = shutil.which(compiler, path=vendor_env.get("Path", vendor_env.get("PATH"))) or compiler
        flags = ["/nologo", "/EHsc", "/std:c++17", "/O2", "/LD", str(inputs[0]), "/link", "/OUT:" + str(LIB)]
    else:
        executable = compiler
        flags = ["-std=c++17", "-O2", "-dynamiclib" if sys.platform == "darwin" else "-shared"]
        if os.name != "nt":
            flags.append("-fPIC")
        flags += [str(inputs[0]), "-o", str(LIB)]
    subprocess.run([executable, *flags], cwd=BUILD, env=vendor_env, check=True)
    return LIB


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--compiler", help="Override compiler discovery")
    args = cli.parse_args()
    print(build(args.compiler, force=True))
