package main

import (
	"encoding/binary"
	"fmt"
	"os"
)

// Matrix is the world model: travel seconds by (origin, destination, hour) and
// distance by (origin, destination). Zones are matrix indices throughout, never
// TLC zone IDs -- translating IDs per lookup cost the Python simulator 281
// million dictionary calls and 38% of its runtime before it was fixed there.
type Matrix struct {
	NZones  int
	NHours  int
	Seconds []float32 // NZones*NZones*NHours, C order
	Miles   []float32 // NZones*NZones
	ZoneIDs []int32
}

const magic = "FLTM"
const formatVersion = 1

func LoadMatrix(path string) (*Matrix, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(raw) < 16 || string(raw[:4]) != magic {
		return nil, fmt.Errorf("%s: not a travel-time matrix", path)
	}
	le := binary.LittleEndian
	version := le.Uint32(raw[4:8])
	if version != formatVersion {
		return nil, fmt.Errorf("%s: format version %d, want %d", path, version, formatVersion)
	}
	z := int(le.Uint32(raw[8:12]))
	h := int(le.Uint32(raw[12:16]))

	want := 16 + (z*z*h+z*z)*4 + z*4
	if len(raw) != want {
		return nil, fmt.Errorf("%s: %d bytes, want %d for %d zones x %d hours",
			path, len(raw), want, z, h)
	}

	m := &Matrix{NZones: z, NHours: h,
		Seconds: make([]float32, z*z*h),
		Miles:   make([]float32, z*z),
		ZoneIDs: make([]int32, z),
	}
	off := 16
	for i := range m.Seconds {
		m.Seconds[i] = f32(le.Uint32(raw[off : off+4]))
		off += 4
	}
	for i := range m.Miles {
		m.Miles[i] = f32(le.Uint32(raw[off : off+4]))
		off += 4
	}
	for i := range m.ZoneIDs {
		m.ZoneIDs[i] = int32(le.Uint32(raw[off : off+4]))
		off += 4
	}
	return m, nil
}

// TravelSeconds returns the travel time from origin to destination at hour.
func (m *Matrix) TravelSeconds(origin, dest, hour int) float64 {
	return float64(m.Seconds[(origin*m.NZones+dest)*m.NHours+hour])
}

func (m *Matrix) DistanceMiles(origin, dest int) float64 {
	return float64(m.Miles[origin*m.NZones+dest])
}

func (m *Matrix) validZone(z int) bool { return z >= 0 && z < m.NZones }
