"""Export the travel-time matrix for the Go service. Regenerated, not committed."""

from fleetsim import fixture
from fleetsim.world import export

if __name__ == "__main__":
    sc = fixture.load()
    p = export.write(sc.world)
    print(f"{p} ({p.stat().st_size / 1e6:.2f} MB, "
          f"{sc.world.n_zones} zones x {sc.world.seconds.shape[2]} hours)")
