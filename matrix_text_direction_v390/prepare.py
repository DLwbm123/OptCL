"""Stage the original training code without copying the base weights, data or packages."""
from pathlib import Path
import shutil
import subprocess
from records import config
from control import eligible

here = Path(__file__).resolve().parent
parent = here.parent/"matrix_text_v388"


def prepare():
    plan = config()
    eligible(here)
    assert not (here/"start.epoch").exists()
    assert shutil.disk_usage(here).free > 105_000_000_000
    for name in ("weights","vendor","data","network.py","inputs.py"):
        original = parent/name
        assert original.exists()
        link = here/name
        if link.is_symlink():
            assert link.resolve() == original.resolve()
        else:
            link.symlink_to(original, target_is_directory=original.is_dir())
    for name in ("study.py", "guard.py"):
        # The unmodified scripts deliberately resolve __file__ to get their own working directory.
        with (here/name).open("x") as f:
            f.write((parent/name).read_text())
    source = (parent/"start.sh").read_text()
    assert source.count(" + 86400 ") == 1 and source.count("ulimit -f 8200000") == 1
    source = source.replace(" + 86400 ", f" + {plan['max_seconds']} ")
    source = source.replace("ulimit -f 8200000", "ulimit -f 5500000")
    source = source.replace("umask 077","umask 077\nexport NUMERIC_CHECK=1")
    with (here/"start.sh").open("x") as f:
        f.write(source)
    subprocess.run(["bash","-n","start.sh"], cwd=here, check=True)
    (here/"check").mkdir(exist_ok=True)
    slots = here.parent/"matrix_text_repeat_v389"/"check"/"slots.json"
    with (here/"check"/"slots.json").open("x") as f:
        f.write(slots.read_text())
    print("prepared", len(plan["jobs"]), "jobs")


if __name__ == "__main__":
    prepare()
