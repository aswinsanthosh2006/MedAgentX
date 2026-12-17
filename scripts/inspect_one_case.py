from getpass import getpass
import synapseclient

def main():
    syn = synapseclient.Synapse()
    token = getpass("Synapse PAT: ").strip()
    syn.login(authToken=token)
    del token

    checks = [
        ("First patient image folder", "syn64872784"),
        ("Expert segmentation folder", "syn64871175"),
    ]

    for label, folder_id in checks:
        print(f"\n--- {label} ({folder_id}) ---")
        for i, item in enumerate(syn.getChildren(folder_id)):
            print(item)
            if i >= 14:
                print("...listing limited to 15 items")
                break

if __name__ == "__main__":
    main()
