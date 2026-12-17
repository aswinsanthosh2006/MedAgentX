import synapseclient
import synapseutils
from pathlib import Path
from getpass import getpass

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / 'data' / 'raw' / 'MAMA-MIA' / 'segmentations' / 'expert'
DEST.mkdir(parents=True, exist_ok=True)

print(f'Dataset destination: {DEST}')
token = getpass("Synapse Personal Access Token: ").strip()
if not token:
    raise ValueError("No token supplied.")

print(f'Logging into Synapse...')
syn = synapseclient.Synapse()
syn.login(authToken=token)

print(f'Downloading expert masks (syn64871175) to {DEST}...')
files = synapseutils.syncFromSynapse(syn, 'syn64871175', path=str(DEST))

print(f'Download complete. Retrieved {len(files)} files.')
