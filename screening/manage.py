"""CLI entry point for local workstation administration."""
import argparse

from . import storage


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["migrate","credentials","seed","expire"])
    cmd = parser.parse_args().command
    storage.migrate()
    if cmd == "credentials":
        from .api import users
        for role in sorted(users()):
            print(role, storage.password(role))
    elif cmd == "seed":
        from .samples import catalog, identify, sample_bytes
        for item in catalog():
            if identify(sample_bytes(item["id"])) != item["id"]:
                raise RuntimeError("Bundled synthetic sample integrity check failed.")
        print(f"{len(catalog())} registered local samples available.")
    elif cmd == "expire":
        print(f"Expired {storage.expire()} case(s).")
    else:
        print("Database schema is current.")


if __name__ == "__main__":
    main()
