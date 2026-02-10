# import jax
import warp as wp

# print(f"JAX backend: {jax.default_backend()}")
# print(f"JAX device count: {jax.device_count()}")

wp.init()
print(f"Warp devices: {wp.get_devices()}")