"""Build a deployment image and optionally import it into Beaker."""
import getopt
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path


HERE = Path(__file__).resolve().parent
GROUP_REVISION = "13b5c0edcce60e66693d8fd6e085eeeec459638c"


def build(component: str, config: str = str(HERE / "beaker.toml"), publish: bool = False,
          workspace: str | None = None, image_name: str | None = None,
          standard_base: str = "vllm/vllm-openai:v0.29.0",
          gvllm_checkout: str = "https://github.com/goncalorafaria/gvllm.git"):
    if component not in ("collector", "openai", "gvllm") or type(publish) is not bool:
        raise ValueError("Choose collector, openai or gvllm and a boolean --publish")
    settings = tomllib.loads(Path(config).read_text())
    tag = image_name or settings["build_names"][component]
    if component == "collector":
        command = ["docker", "build", "-f", str(HERE / "collector.Dockerfile"), "-t", tag, str(HERE.parent)]
    else:
        base = standard_base
        if component == "gvllm":
            base = f"tmax-gvllm-base:{GROUP_REVISION}"
            with tempfile.TemporaryDirectory() as directory:
                source = Path(directory) / "gvllm"
                subprocess.run(["git", "clone", "--no-checkout", gvllm_checkout, source], check=True)
                subprocess.run(["git", "-C", source, "checkout", "--detach", GROUP_REVISION], check=True)
                subprocess.run(["docker", "build", "--target", "vllm-openai", "-f",
                                source / "docker/Dockerfile", "-t", base, source], check=True)
        command = ["docker", "build", "--build-arg", f"ENGINE_BASE={base}", "-f",
                   str(HERE / "engine.Dockerfile"), "-t", tag, str(HERE)]
    subprocess.run(command, check=True)
    if publish:
        image_id = subprocess.check_output(["docker", "image", "inspect", "--format", "{{.Id}}", tag], text=True).strip()
        subprocess.run(["beaker", "image", "create", image_id, "--name", tag,
                        "--workspace", workspace or settings["workspace"]], check=True)


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if not arguments or arguments[0] in ("-h", "--help"):
        print("Usage: build_images.py {collector,openai,gvllm} [--publish] "
              "[--config PATH] [--workspace NAME] [--image-name NAME] "
              "[--standard-base IMAGE] [--gvllm-checkout REPO]")
        sys.exit(0 if arguments else 2)
    flags = ["config=", "workspace=", "image-name=", "standard-base=", "gvllm-checkout="]
    try:
        options, extra = getopt.getopt(arguments[1:], "", ["publish", *flags])
    except getopt.GetoptError as error:
        sys.exit(str(error))
    if extra:
        sys.exit(f"Unexpected arguments: {extra}")
    settings = {key[2:].replace("-", "_"): value for key, value in options}
    if "publish" in settings:
        settings["publish"] = True
    build(arguments[0], **settings)
