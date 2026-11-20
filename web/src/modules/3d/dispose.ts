import { Mesh, Texture, type Object3D } from 'three'

/** Frees the GPU resources of every mesh under `root`, then detaches its children. */
export function clear(root: Object3D) {
  root.traverse(child => {
    if (!(child instanceof Mesh)) return
    child.geometry.dispose()
    for (const material of Array.isArray(child.material) ? child.material : [child.material]) {
      for (const value of Object.values(material)) if (value instanceof Texture) value.dispose()
      material.dispose()
    }
  })
  root.clear()
}
