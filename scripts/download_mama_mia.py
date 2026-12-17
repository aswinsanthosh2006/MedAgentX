from getpass import getpass
from pathlib import Path

import synapseclient
import synapseutils

ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "data" / "raw" / "MAMA-MIA"


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)

    print(f"Dataset destination: {DESTINATION}")
    print("Enter your Synapse token when prompted. It will not be echoed.")

    token = getpass("Synapse Personal Access Token: ").strip()
    if not token:
        raise ValueError("No token supplied.")

    syn = synapseclient.Synapse()
    syn.login(authToken=token)
    del token

    print("Authentication successful.")
    print("Starting recursive dataset download.")
    print("Keep the SSD connected and do not close this terminal.")

    files = synapseutils.syncFromSynapse(
        syn,
        entity="syn60868042",
        path=str(DESTINATION),
    )

    print(f"Download operation finished. Returned items: {len(files)}")
    print(f"Inspect the downloaded files in: {DESTINATION}")


if __name__ == "__main__":
    main()
