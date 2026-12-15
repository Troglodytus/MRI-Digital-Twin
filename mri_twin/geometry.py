"""Physical scene geometry in SI units; no GUI dependencies."""
from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class WaterSphere:
    radius_m: float = 0.080
    center_m: tuple[float, float, float] = (0., 0., 0.)
    proton_density: float = 1.0
    t1_s: float = 3.0
    t2_s: float = 2.0
    susceptibility_si: float = -9.05e-6
    temperature_c: float = 20.0
    inner_radius_m: float = 0.0  # zero preserves the pure-water phantom
    fat_proton_density: float = 0.90
    fat_t1_s: float = 0.350
    fat_t2_s: float = 0.065
    fat_t2star_s: float = 0.035
    fat_shift_ppm: float = -3.4
    kind: str = "sphere"  # or brain: synthetic ellipsoidal head with ventricles

    def contains(self, points_m: np.ndarray) -> np.ndarray:
        """Evaluate the ideal water/air boundary at physical positions."""
        return self.tissue_labels(points_m) != 0


    def tissue_labels(self, points_m: np.ndarray) -> np.ndarray:
        if self.kind == "brain":
            # Analytic synthetic anatomy, all distances normalized by outer radius.
            x,y,z=np.moveaxis((np.asarray(points_m)-self.center_m)/self.radius_m,-1,0)
            outer=(x/.90)**2+(y/1.0)**2+(z/.96)**2<=1
            r=np.sqrt((x/.82)**2+(y/.91)**2+(z/.88)**2)
            theta=np.arctan2(y,x)
            # Modulated cortical boundary and white-matter core; not a patient atlas.
            cortex=r<=1+.025*np.cos(11*theta+5*z)+.018*np.sin(17*theta-4*z)
            white=r<.78+.045*np.cos(9*theta+5*z)+.025*np.sin(15*theta)
            labels=np.zeros(x.shape,np.uint8); labels[outer]=2
            labels[outer&cortex]=3; labels[outer&cortex&white]=4
            # Curved paired lateral ventricles with anterior/posterior horns.
            cx=.15+.11*y*y+.025*np.sin(7*y)
            vent=((np.abs(x)-cx)/(.075+.035*np.cos(5*y)))**2+((y-.02)/.43)**2+((z-.09-.10*y)/.13)**2<=1
            horns=((np.abs(x)-.27)/.10)**2+((y+.32)/.17)**2+((z-.04)/.11)**2<=1
            third=(x/.045)**2+((y+.05)/.15)**2+((z+.07)/.20)**2<=1
            labels[outer&cortex&(vent|horns|third)]=1
            return labels
        distance = np.linalg.norm(np.asarray(points_m) - self.center_m, axis=-1)
        labels = (distance <= self.radius_m).astype(np.uint8)
        if self.inner_radius_m > 0:
            labels[distance <= self.inner_radius_m] = 2
        return labels


@dataclass(frozen=True)
class ReceiveLoop:
    channel: int
    center_m: tuple[float, float, float]
    normal: tuple[float, float, float]
    radius_m: float

    def points_m(self, segments: int = 128) -> np.ndarray:
        """Closed oriented filament, ready for later Biot–Savart integration."""
        if segments < 3:
            raise ValueError("At least three segments are required.")
        n = np.asarray(self.normal, dtype=float)
        n /= np.linalg.norm(n)
        ref = np.array([0., 0., 1.])
        if abs(n @ ref) > 0.99:
            ref = np.array([1., 0., 0.])
        u = np.cross(ref, n)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        t = np.linspace(0, 2 * np.pi, segments + 1)
        p = np.asarray(self.center_m) + self.radius_m * (
            np.cos(t)[:, None] * u + np.sin(t)[:, None] * v
        )
        p[-1] = p[0]
        return p


@dataclass(frozen=True)
class ReceiveArray:
    channels: int = 16
    ring_radius_m: float = 0.120
    loop_radius_m: float = 0.018
    axial_position_m: float = 0.0

    def loops(self) -> tuple[ReceiveLoop, ...]:
        """Equally spaced tangential loops with inward-facing normals."""
        if self.channels < 1 or self.ring_radius_m <= 0 or self.loop_radius_m <= 0:
            raise ValueError("Invalid receive array geometry.")
        result = []
        for i in range(self.channels):
            theta = 2 * np.pi * i / self.channels
            x, y = float(np.cos(theta)), float(np.sin(theta))
            result.append(ReceiveLoop(
                i + 1,
                (self.ring_radius_m * x, self.ring_radius_m * y, self.axial_position_m),
                (-x, -y, 0.),
                self.loop_radius_m,
            ))
        return tuple(result)


@dataclass(frozen=True)
class Scanner:
    b0_t: float = 3.0
    bore_radius_m: float = 0.300
    display_bore_length_m: float = 0.500
    phantom: WaterSphere = field(default_factory=WaterSphere)
    receive: ReceiveArray = field(default_factory=ReceiveArray)

    @property
    def larmor_mhz(self) -> float:
        return 42.57747892 * self.b0_t
