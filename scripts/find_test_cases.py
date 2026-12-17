from getpass import getpass
import synapseclient

syn = synapseclient.Synapse()
token = getpass("Synapse PAT: ").strip()
syn.login(authToken=token)
del token

images_folder = "syn64871114"
targets = {"DUKE_019", "DUKE_021", "DUKE_028", "DUKE_044"}

print("\nMatching image folders:")
for item in syn.getChildren(images_folder):
    name = item.get("name", "")
    if name in targets or any(name.startswith(t) for t in targets):
        print(item)

print("\nExpert masks:")
for item in syn.getChildren("syn64871175"):
    if item.get("name", "").replace(".nii.gz", "") in targets:
        print(item)
