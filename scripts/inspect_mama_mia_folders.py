from getpass import getpass
import synapseclient

FOLDERS = {
    "images": "syn64871114",
    "segmentations": "syn64871173",
}

def main():
    syn = synapseclient.Synapse()
    token = getpass("Synapse PAT: ").strip()
    syn.login(authToken=token)
    del token

    for name, folder_id in FOLDERS.items():
        print(f"\n{'=' * 20} {name.upper()} {'=' * 20}")
        children = syn.getChildren(folder_id)
        count = 0

        for item in children:
            print(item)
            count += 1

        print(f"Immediate items listed: {count}")

if __name__ == "__main__":
    main()
