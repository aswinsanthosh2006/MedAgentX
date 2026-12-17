from getpass import getpass
import synapseclient

def main():
    syn = synapseclient.Synapse()

    token = getpass("Enter your Synapse PAT: ").strip()
    if not token:
        raise ValueError("No token provided.")

    syn.login(authToken=token)
    del token

    print("\nAuthenticated. Inspecting MAMA-MIA dataset...\n")

    entity = syn.get("syn60868042")
    print("Dataset:", entity)

    children = syn.getChildren("syn60868042")

    for item in children:
        print(item)

if __name__ == "__main__":
    main()
