"""Recover exact-version release artifacts from a completed Release run.

Only same-repository, same-workflow, immutable-tag artifacts from successful
build jobs are accepted. Downloaded archives must match their GitHub digest.
This command never publishes or rebuilds anything.
"""

import email
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REQUIRED = {
    "sdist": ("build / sdist", "pulserver", "sdist"),
    "wheels-ubuntu-latest": ("build / ubuntu-latest", "pulserver", "linux"),
    "wheels-windows-latest": ("build / windows-latest", "pulserver", "win_amd64"),
}


def require(condition, message):
    """Fail closed with a readable diagnostic when an invariant is false."""
    if not condition:
        raise RuntimeError(message)


def executable(name):
    """Resolve a fixed tool from the trusted runner PATH to an absolute path."""
    require(name in {"git", "gh"}, "Unexpected executable")
    path = shutil.which(name)
    require(path is not None, f"Missing required tool: {name}")
    return str(Path(path).resolve(strict=True))


def api(path):
    """Read JSON from an authenticated GitHub Actions REST endpoint."""
    # Endpoints are constructed below from fixed paths and validated IDs; no shell.
    return json.loads(
        subprocess.check_output([executable("gh"), "api", path])  # noqa: S603
    )


def git(*args):
    """Run a fixed Git operation against the checked-out repository."""
    # Only the fixed rev-parse operation and a validated tag are passed here.
    return subprocess.check_output(  # noqa: S603
        [executable("git"), *args], text=True
    ).strip()


def canonical(name):
    """Normalize a distribution name according to PyPI conventions."""
    return re.sub(r"[-_.]+", "-", name).lower()


def metadata(data, package, version):
    """Validate distribution metadata against the requested package and version."""
    info = email.message_from_bytes(data)
    require(canonical(info["Name"]) == package, f"Unexpected name: {info['Name']}")
    require(info["Version"] == version, f"Unexpected version: {info['Version']}")


def check_files(directory, package, platform, version):
    """Require the complete supported distribution set and exact metadata."""
    files = sorted(directory.iterdir())
    require(files and all(f.is_file() for f in files), f"No flat files in {directory}")
    if platform == "sdist":
        require(
            len(files) == 1 and files[0].name == f"{package}-{version}.tar.gz",
            f"Unexpected source distribution: {files}",
        )
        with tarfile.open(files[0], "r:gz") as archive:
            members = [
                m
                for m in archive.getmembers()
                if m.name.count("/") == 1
                and m.name.endswith("/PKG-INFO")
                and m.isfile()
            ]
            require(len(members) == 1, "Missing or ambiguous source PKG-INFO")
            metadata(archive.extractfile(members[0]).read(), package, version)
        return
    interpreters = {"cp310", "cp311", "cp312", "cp313", "cp314"}
    require(len(files) == len(interpreters), f"Unexpected wheel count for {directory}")
    found = set()
    for file in files:
        require(file.suffix == ".whl", f"Unexpected file {file}")
        stem = file.stem.split("-")
        require(
            len(stem) == 5
            and canonical(stem[0]) == package
            and stem[1] == version
            and stem[2] in interpreters
            and stem[3] == stem[2],
            f"Incorrect wheel name/version/ABI: {file.name}",
        )
        plat = stem[-1]
        expected_platform = (
            plat == "win_amd64"
            if platform == "win_amd64"
            else all(
                p.startswith("manylinux") and p.endswith("x86_64")
                for p in plat.split(".")
            )
        )
        require(expected_platform, f"Unexpected platform: {file.name}")
        require(stem[2] not in found, f"Duplicate Python ABI: {file.name}")
        found.add(stem[2])
        with zipfile.ZipFile(file) as wheel:
            members = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
            require(len(members) == 1, f"Missing or ambiguous wheel metadata: {file}")
            metadata(wheel.read(members[0]), package, version)
    require(found == interpreters, "Missing supported interpreter wheels")


def ensure_unpublished(package, version):
    """Refuse recovery if the version already exists on PyPI."""
    url = f"https://pypi.org/pypi/{package}/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=30):
            raise RuntimeError(
                f"{package} {version} already exists on PyPI; use a separate reviewed recovery"
            )
    except urllib.error.HTTPError as error:
        require(error.code == 404, f"PyPI check failed: HTTP {error.code}")


def recover(repo, tag, run_id, output):
    """Verify provenance and extract unchanged distributions without publishing."""
    require(re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag), "Invalid release tag")
    require(re.fullmatch(r"[0-9]+", run_id), "Invalid source run ID")
    version = tag[1:]
    sha = git("rev-parse", f"refs/tags/{tag}^{{commit}}")
    require(re.fullmatch(r"[0-9a-f]{40}", sha), "Invalid resolved commit SHA")
    # Fixed ancestry command with the validated SHA, never a shell expression.
    subprocess.run(  # noqa: S603
        [executable("git"), "merge-base", "--is-ancestor", sha, "origin/main"],
        check=True,
    )
    require(
        re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo), "Invalid repository"
    )
    root = f"repos/{repo}/actions"
    workflow = api(f"{root}/workflows/tags-release.yml")
    run = api(f"{root}/runs/{run_id}")
    require(run["workflow_id"] == workflow["id"], "Wrong source workflow")
    require(
        run["head_sha"] == sha and run["head_branch"] == tag,
        "Source run is not the exact release tag",
    )
    require(
        run["repository"]["full_name"] == repo
        and run["head_repository"]["full_name"] == repo,
        "Wrong source repository",
    )
    require(
        run["event"] in ("push", "workflow_dispatch") and run["status"] == "completed",
        "Source must be a completed tagged release run",
    )
    jobs = api(f"{root}/runs/{run_id}/jobs?filter=all&per_page=100")
    require(jobs["total_count"] <= 100, "Unexpected number of jobs; inspect manually")
    latest = {}
    for job in sorted(jobs["jobs"], key=lambda j: j["id"]):
        latest[job["name"]] = job["conclusion"]
    for job_name, _, _ in REQUIRED.values():
        require(
            latest.get(job_name) == "success",
            f"Required build did not succeed: {job_name}",
        )
    artifacts = api(f"{root}/runs/{run_id}/artifacts?per_page=100")
    require(artifacts["total_count"] <= 100, "Unexpected number of artifacts")
    for package in sorted({p for _, p, _ in REQUIRED.values()}):
        ensure_unpublished(package, version)
    output.mkdir()
    for name, (_, package, platform) in REQUIRED.items():
        matches = [a for a in artifacts["artifacts"] if a["name"] == name]
        require(len(matches) == 1, f"Missing or duplicate artifact: {name}")
        artifact = matches[0]
        require(not artifact["expired"], f"Expired artifact: {name}")
        require(
            artifact["workflow_run"]["id"] == int(run_id)
            and artifact["workflow_run"]["head_sha"] == sha,
            f"Wrong artifact lineage: {name}",
        )
        digest = artifact.get("digest", "")
        require(re.fullmatch(r"sha256:[0-9a-f]{64}", digest), f"Missing SHA256: {name}")
        require(
            isinstance(artifact["id"], int) and artifact["id"] > 0,
            "Invalid artifact ID",
        )
        archive = output / f"{name}.zip"
        with archive.open("wb") as stream:
            # The endpoint and artifact ID were verified above; no shell.
            subprocess.run(  # noqa: S603
                [executable("gh"), "api", f"{root}/artifacts/{artifact['id']}/zip"],
                stdout=stream,
                check=True,
            )
        with archive.open("rb") as file:
            actual_digest = "sha256:" + hashlib.file_digest(file, "sha256").hexdigest()
        require(actual_digest == digest, f"Artifact digest mismatch: {name}")
        directory = output / name
        directory.mkdir()
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                require(
                    not member.is_dir()
                    and Path(member.filename).name == member.filename
                    and "/" not in member.filename
                    and "\\" not in member.filename
                    and member.filename not in (".", ".."),
                    f"Unexpected archive path: {member.filename}",
                )
                destination = directory / member.filename
                with destination.open("xb") as file:
                    file.write(zipped.read(member))
        archive.unlink()
        check_files(directory, package, platform, version)
        print(f"Verified {name}: artifact {artifact['id']} {digest}", flush=True)
    print(f"Verified release {tag} at {sha} from run {run_id}")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
        out.write(f"sha={sha}\n")


if __name__ == "__main__":
    require(os.environ["GITHUB_REF"] == "refs/heads/main", "Recovery must run on main")
    recover(
        os.environ["GITHUB_REPOSITORY"], sys.argv[1], sys.argv[2], Path("recovered")
    )
