"""Rebuild the committed CI fixture. Run locally; commit what it writes."""

from fleetsim.fixture import build

if __name__ == "__main__":
    info = build()
    print(f"{info['requests']:,} requests")
    print(f"  requests.npz    {info['requests_mb']:.2f} MB")
    print(f"  travel_time.npz {info['matrix_mb']:.2f} MB")
