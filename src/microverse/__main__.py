import base64
import json
import shutil
import subprocess
import sys
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from tempfile import TemporaryDirectory

from cyclopts import App


app = App()

@app.command
def build(
    *,
    environment: str = "environment",
):
    """Build the Microverse site."""
    environment = Path(environment)
    version = "0.1.6"
    here = Path(__file__).absolute().parent
    index_html = (here / "index.html").read_text()
    service_worker_js = (here / "service-worker.js").read_text()
    main = (here / "main.py").read_text()
    websocket = (here / "websocket.js").read_text()
    empack_config = (here / "empack_config.yaml").read_text()

    build_dir = Path("build").absolute()
    env_dir = Path("env").absolute()
    shutil.rmtree(build_dir, ignore_errors=True)
    build_dir.mkdir()

    shutil.rmtree(env_dir, ignore_errors=True)
    call(f'micromamba create -f {environment / "environment.yml"} --platform emscripten-wasm32 --prefix {env_dir} --relocate-prefix "/" --yes')

    for filename in (env_dir / "lib_js" / "pyjs").glob("*"):
        shutil.copy(filename, build_dir)

    (Path(sys.prefix) / "share" / "empack" / "empack_config.yaml").write_text(empack_config)
    call(f"empack pack env --env-prefix {env_dir} --outdir {build_dir} --no-use-cache")
    # to be removed when jupyter-shell is on conda-forge:
    site_packages = next((env_dir / "lib").glob("python*/site-packages"))
    with TemporaryDirectory() as wheel_dir:
        # empack only tracks Conda packages. Mount these pure-Python wheels
        # separately, including their entry-point metadata.
        subprocess.run(
            [
                sys.executable, "-m", "pip", "install",
                "--platform", "any", "--only-binary=:all:",
                "--no-deps", "--no-compile",
                "--target", wheel_dir,
                "jupyter-shell==0.1.0", "anyshell==0.7.0", "anytext==9.5.0",
                "dulwich==1.2.22",
            ],
            check=True,
        )
        subprocess.run(
            [
                "empack", "pack", "dir", "--host-dir", wheel_dir,
                "--mount-dir", "/" + site_packages.relative_to(env_dir).as_posix(),
                "--outname", "jupyter-shell.tar.gz", "--outdir", str(build_dir),
            ],
            check=True,
        )
    call(f"empack pack append --env-meta {build_dir} --tarfile {build_dir / 'jupyter-shell.tar.gz'}")
    #
    call(f"empack pack dir --host-dir {environment / 'contents'} --mount-dir /contents --outname contents.tar.gz --outdir {build_dir}")
    call(f"empack pack append --env-meta {build_dir} --tarfile {build_dir / 'contents.tar.gz'}")

    index = (
        index_html.replace("VERSION", version)
    )
    (build_dir / "index.html").write_text(index)

    service_worker = (
        service_worker_js
        .replace("MAIN", main)
        .replace("VERSION", version)
        .replace("WEBSOCKET", websocket)
    )
    (build_dir / "service-worker.js").write_text(service_worker)

    shutil.copy(here / "kernel-web-worker.js", build_dir)

@app.command
def serve(
    *,
    port: int = 8000,
):
    """Serve the existing Microverse build."""
    build_dir = Path("build").absolute()
    if not (build_dir / "index.html").is_file():
        raise ValueError("No Microverse build found. Run `microverse build` first.")

    class StaticHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=build_dir, **kwargs)

    with HTTPServer(("0.0.0.0", port), StaticHandler) as server:
        print(f"Running server at http://127.0.0.1:{server.server_port}")
        server.serve_forever()


def call(command: str):
    subprocess.run(command, check=True, shell=True)


def main():
    app()


if __name__ == "__main__":
    app()
