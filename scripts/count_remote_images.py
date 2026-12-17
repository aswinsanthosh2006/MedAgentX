import synapseclient
from collections import deque

syn = synapseclient.Synapse()
syn.login()

root = "syn64871114"
queue = deque([root])
folders = 0
files = 0
remote_bytes = 0

while queue:
    folder_id = queue.popleft()
    folders += 1

    for item in syn.getChildren(folder_id):
        item_type = item.get("type", "")
        if "Folder" in item_type:
            queue.append(item["id"])
        elif "File" in item_type:
            files += 1

            # File size may require fetching metadata.
            try:
                entity = syn.get(item["id"])
                remote_bytes += getattr(entity, "properties", {}).get("size", 0) or 0
            except Exception:
                pass

    if folders % 100 == 0:
        print(f"Folders inspected: {folders}; files found: {files}")

print("\n--- REMOTE SYNAPSE SUMMARY ---")
print("Folders inspected:", folders)
print("Remote files found:", files)
print("Remote size (GiB, if available):", round(remote_bytes / (1024**3), 2))
