import sys

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

MIN_VERSION_LIBS = ["langchain-core"]


def get_min_version(version: str) -> str:
    specifiers = SpecifierSet(version)
    lower_bounds = [
        Version(specifier.version)
        for specifier in specifiers
        if specifier.operator in (">=", "==") and "*" not in specifier.version
    ]
    if not lower_bounds:
        raise ValueError(f"No inclusive minimum version in: {version}")
    minimum = max(lower_bounds)
    if minimum not in specifiers:
        raise ValueError(f"Minimum version {minimum} is excluded by: {version}")
    return str(minimum)


def get_min_version_from_toml(toml_path: str):
    # Parse the TOML file
    with open(toml_path, "rb") as file:
        toml_data = tomllib.load(file)

    dependencies = {}
    for dependency in toml_data["project"]["dependencies"]:
        requirement = Requirement(dependency)
        dependencies[requirement.name] = str(requirement.specifier)

    # Initialize a dictionary to store the minimum versions
    min_versions = {}

    # Iterate over the libs in MIN_VERSION_LIBS
    for lib in MIN_VERSION_LIBS:
        # Check if the lib is present in the dependencies
        if lib in dependencies:
            # Get the version string
            version_string = dependencies[lib]

            # Use get_min_version to get the minimum supported version from version_string
            min_version = get_min_version(version_string)

            # Store the minimum version in the min_versions dictionary
            min_versions[lib] = min_version

    return min_versions


# Get the TOML file path from the command line argument
toml_file = sys.argv[1]

# Call the function to get the minimum versions
min_versions = get_min_version_from_toml(toml_file)

print(" ".join([f"{lib}=={version}" for lib, version in min_versions.items()]))
