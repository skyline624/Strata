import { useEffect, useRef, useState } from 'react'
import { useDraft } from '../media/draft'
import { mediaUrl, useUploadMedia } from '../media/api'
import { Button } from '../../ui/Button'
import s from '../media/Studio.module.css'
import { AmbientLight, BoxGeometry, Color, DirectionalLight, Group, Mesh, MeshStandardMaterial, PerspectiveCamera, Scene, SphereGeometry, WebGLRenderer } from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js'

interface Shape { form: 'cube' | 'sphere'; color: string; x: number; y: number; z: number }
const initial = { shapes: [] as Shape[] }
function clear(group: Group) {
  for (const child of [...group.children]) {
    const m = child as Mesh<BoxGeometry | SphereGeometry, MeshStandardMaterial>
    m.geometry.dispose()
    m.material.dispose()
    group.remove(m)
  }
}
export default function ScenePage() {
  const [draft, set] = useDraft('sia.image.scene', initial)
  const canvas = useRef<HTMLCanvasElement>(null)
  const group = useRef<Group | null>(null)
  const [error, setError] = useState('')
  const upload = useUploadMedia()
  useEffect(() => {
    if (!canvas.current) return
    let renderer: WebGLRenderer
    try { renderer = new WebGLRenderer({ canvas: canvas.current, antialias: true, preserveDrawingBuffer: true }) }
    catch { /* oxlint-disable-next-line react/set-state-in-effect -- report failure to initialize an external renderer */
      setError('WebGL est indisponible dans ce navigateur.'); return }
    const scene = new Scene()
    scene.background = new Color(0x282c32)
    const objects = new Group()
    scene.add(objects, new AmbientLight(0xffffff, 1.3))
    group.current = objects
    const light = new DirectionalLight(0xffffff, 2)
    light.position.set(4, 6, 4)
    scene.add(light)
    const camera = new PerspectiveCamera(42, 2, .1, 250)
    camera.position.set(5, 4, 7)
    const controls = new OrbitControls(camera, canvas.current)
    controls.update()
    const resize = new ResizeObserver(() => {
      const width = canvas.current?.clientWidth || 640
      renderer.setSize(width, 320, false)
      camera.aspect = width / 320
      camera.updateProjectionMatrix()
    })
    resize.observe(canvas.current)
    renderer.setAnimationLoop(() => renderer.render(scene, camera))
    return () => { renderer.setAnimationLoop(null); resize.disconnect(); controls.dispose(); clear(objects); renderer.dispose(); group.current = null }
  }, [])
  useEffect(() => {
    const objects = group.current
    if (!objects) return
    clear(objects)
    for (const shape of draft.shapes) {
      const mesh = new Mesh(shape.form === 'cube' ? new BoxGeometry() : new SphereGeometry(.62, 32, 16), new MeshStandardMaterial({ color: shape.color }))
      mesh.position.set(shape.x, shape.y, shape.z)
      objects.add(mesh)
    }
  }, [draft.shapes])
  function change(i: number, patch: Partial<Shape>) {
    set(d => ({ shapes: d.shapes.map((shape, index) => index === i ? { ...shape, ...patch } : shape) }))
  }
  async function exportGlb() {
    if (!group.current) return
    try {
      const result = await new GLTFExporter().parseAsync(group.current, { binary: true })
      if (!(result instanceof ArrayBuffer)) throw Error('Export GLB indisponible')
      const a = document.createElement('a')
      a.href = URL.createObjectURL(new Blob([result]))
      a.download = 'scene.glb'
      a.click()
      setTimeout(() => URL.revokeObjectURL(a.href), 30000)
    } catch (e) { setError(String(e)) }
  }
  return <section className={s.stack}><canvas ref={canvas} aria-label="Aperçu 3D de la scène" style={{ width: '100%', height: 320 }} />
    <div className={s.row}>{(['cube', 'sphere'] as const).map(form => <Button key={form} onClick={() => set(d => ({ shapes: [...d.shapes, { form, color: '#d58d68', x: 0, y: 0, z: 0 }] }))}>{form === 'cube' ? 'Ajouter un cube' : 'Ajouter une sphère'}</Button>)}</div>
    {draft.shapes.map((shape, i) => <fieldset className={s.row} key={i}><legend>{shape.form} {i + 1}</legend>
      {(['x', 'y', 'z'] as const).map(axis => <label key={axis}>{axis.toUpperCase()} <input type="number" step=".25" value={shape[axis]} onChange={e => { if (Number.isFinite(e.target.valueAsNumber)) change(i, { [axis]: e.target.valueAsNumber }) }} /></label>)}
      <label>Couleur <input type="color" value={shape.color} onChange={e => change(i, { color: e.target.value })} /></label>
      <Button onClick={() => set(d => ({ shapes: d.shapes.filter((_, index) => index !== i) }))}>Retirer</Button></fieldset>)}
    <Button disabled={!draft.shapes.length || !!error} onClick={() => void exportGlb()}>Exporter la scène en GLB</Button>
    <Button loading={upload.isPending} disabled={!draft.shapes.length || !!error} onClick={() => {
      canvas.current?.toBlob(blob => {
        if (blob) upload.mutate(new File([blob], 'maquette.png', { type: 'image/png' }))
        else setError('Le rendu de la scène a échoué.')
      }, 'image/png')
    }}>Enregistrer le rendu dans la bibliothèque</Button>
    {upload.data && <a href={mediaUrl(upload.data.id)}>Ouvrir le rendu enregistré</a>}
    {upload.error && <p role="alert">{upload.error.message}</p>}
    {error && <p role="alert">{error}</p>}</section>
}
