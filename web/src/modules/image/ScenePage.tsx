import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { LoadingManager, Texture } from 'three'
import { MediaPicker } from '../media/MediaPicker'
import { api } from '../../api/client'
import { CreativeResult } from './CreativeResult'
import { useEffect, useRef, useState } from 'react'
import { useDraft } from '../media/draft'
import { mediaUrl, useUploadMedia } from '../media/api'
import { Button } from '../../ui/Button'
import s from '../media/Studio.module.css'
import { AmbientLight, BoxGeometry, Color, DirectionalLight, Group, Mesh, MeshStandardMaterial, PerspectiveCamera, Scene, SphereGeometry, WebGLRenderer } from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFExporter } from 'three/addons/exporters/GLTFExporter.js'

interface Shape { form: 'cube' | 'sphere' | 'model'; mediaId?: string; color: string; x: number; y: number; z: number }
const initial = { imageId: '', meshId: '', renderTask: '', sceneId: '', taskId: '', shapes: [] as Shape[] }
function clear(group: Group) {
  group.traverse(child => {
    if (!(child instanceof Mesh)) return
    child.geometry.dispose()
    for (const material of Array.isArray(child.material) ? child.material : [child.material]) {
      for (const value of Object.values(material)) if (value instanceof Texture) value.dispose()
      material.dispose()
    }
  })
  group.clear()
}
export default function ScenePage() {
  const [draft, set] = useDraft('sia.image.scene', initial)
  const canvas = useRef<HTMLCanvasElement>(null)
  const group = useRef<Group | null>(null)
  const [error, setError] = useState('')
  const [picker, pick] = useState<'image' | 'mesh' | 'place' | null>(null)
  const [starting, start] = useState(false)
  const [loading, setLoading] = useState(false)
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
    const abort = new AbortController()
    const manager = new LoadingManager()
    manager.setURLModifier(url => {
      if (!url.startsWith('blob:')) throw Error('Ce GLB contient une ressource externe.')
      return url
    })
    const loader = new GLTFLoader(manager)
    async function add(shape: Shape) {
      let object
      if (shape.form === 'model' && shape.mediaId) {
        const response = await fetch(mediaUrl(shape.mediaId), { signal: abort.signal })
        if (!response.ok) throw Error('Modèle indisponible dans la bibliothèque.')
        object = (await loader.parseAsync(await response.arrayBuffer(), '')).scene
        if (abort.signal.aborted) { clear(object); return }
      } else {
        object = new Mesh(shape.form === 'cube' ? new BoxGeometry() : new SphereGeometry(.62, 32, 16), new MeshStandardMaterial({ color: shape.color }))
      }
      object.position.set(shape.x, shape.y, shape.z)
      objects?.add(object)
    }
    // oxlint-disable-next-line react/set-state-in-effect -- asynchronous GLB loads must finish before export
    setLoading(true)
    void Promise.allSettled(draft.shapes.map(add)).then(results => {
      if (abort.signal.aborted) return
      const failure = results.find(r => r.status === 'rejected')
      setError(failure ? String(failure.reason) : '')
      setLoading(false)
    })
    return () => abort.abort()
  }, [draft.shapes])
  function change(i: number, patch: Partial<Shape>) {
    set(d => ({ ...d, shapes: d.shapes.map((shape, index) => index === i ? { ...shape, ...patch } : shape) }))
  }
  const place = (mediaId: string) => set(d => ({ ...d, shapes: [...d.shapes, { form: 'model', mediaId, color: '#ffffff', x: 0, y: 0, z: 0 }] }))
  async function generate(texture: boolean) {
    start(true); setError('')
    try {
      const r = await api<{ taskId: string }>('/api/image/models-3d', { method: 'POST',
        body: { imageId: draft.imageId, meshId: texture ? draft.meshId : null } })
      set(d => ({ ...d, taskId: r.taskId }))
    } catch (e) { setError(String(e)) } finally { start(false) }
  }
  async function exportGlb(render = false) {
    if (!group.current) return
    try {
      const result = await new GLTFExporter().parseAsync(group.current, { binary: true })
      if (!(result instanceof ArrayBuffer)) throw Error('Export GLB indisponible')
      if (render) {
        const scene = await upload.mutateAsync(new File([result], 'scene.glb', { type: 'model/gltf-binary' }))
        set(d => ({ ...d, sceneId: scene.id }))
        const r = await api<{ taskId: string }>(`/api/image/scenes/${scene.id}/render`, { method: 'POST' })
        set(d => ({ ...d, renderTask: r.taskId }))
        return
      }
      const a = document.createElement('a')
      a.href = URL.createObjectURL(new Blob([result]))
      a.download = 'scene.glb'
      a.click()
      setTimeout(() => URL.revokeObjectURL(a.href), 30000)
    } catch (e) { setError(String(e)) }
  }
  return <section className={s.stack}><canvas ref={canvas} aria-label="Aperçu 3D de la scène" style={{ width: '100%', height: 320 }} />
    <div className={s.row}>
      <Button onClick={() => pick('image')}>{draft.imageId ? 'Changer l’image de référence' : 'Choisir une image de référence'}</Button>
      <Button onClick={() => pick('mesh')}>{draft.meshId ? 'Changer le maillage à texturer' : 'Choisir le maillage à texturer'}</Button>
      <Button disabled={!draft.imageId || starting} onClick={() => void generate(false)}>Générer un modèle 3D</Button>
      <Button disabled={!draft.imageId || !draft.meshId || starting} onClick={() => void generate(true)}>Texturer le maillage</Button>
      <Button onClick={() => pick('place')}>Ouvrir un GLB de la bibliothèque</Button></div>
    <MediaPicker open={!!picker} onClose={() => pick(null)} kind={picker === 'image' ? 'image' : 'model'} title="Bibliothèque"
      onPick={m => { if (picker === 'place') place(m.id); else set(d => ({ ...d, [picker === 'image' ? 'imageId' : 'meshId']: m.id })); pick(null) }} />
    {draft.taskId && <CreativeResult id={draft.taskId} place={place} />}
    <div className={s.row}>{(['cube', 'sphere'] as const).map(form => <Button key={form} onClick={() => set(d => ({ ...d, shapes: [...d.shapes, { form, color: '#d58d68', x: 0, y: 0, z: 0 }] }))}>{form === 'cube' ? 'Ajouter un cube' : 'Ajouter une sphère'}</Button>)}</div>
    {draft.shapes.map((shape, i) => <fieldset className={s.row} key={i}><legend>{shape.form} {i + 1}</legend>
      {(['x', 'y', 'z'] as const).map(axis => <label key={axis}>{axis.toUpperCase()} <input type="number" step=".25" value={shape[axis]} onChange={e => { if (Number.isFinite(e.target.valueAsNumber)) change(i, { [axis]: e.target.valueAsNumber }) }} /></label>)}
      {shape.form !== 'model' && <label>Couleur <input type="color" value={shape.color} onChange={e => change(i, { color: e.target.value })} /></label>}
      <Button onClick={() => set(d => ({ ...d, shapes: d.shapes.filter((_, index) => index !== i) }))}>Retirer</Button></fieldset>)}
    <Button disabled={!draft.shapes.length || loading || !!error} onClick={() => void exportGlb()}>Exporter la scène en GLB</Button>
    <Button loading={upload.isPending} disabled={!draft.shapes.length || loading || !!error} onClick={() => {
      canvas.current?.toBlob(blob => {
        if (blob) upload.mutate(new File([blob], 'maquette.png', { type: 'image/png' }))
        else setError('Le rendu de la scène a échoué.')
      }, 'image/png')
    }}>Enregistrer le rendu dans la bibliothèque</Button>
    <Button disabled={loading || !draft.shapes.length || upload.isPending} onClick={() => void exportGlb(true)}>Enregistrer la scène et lancer le rendu Blender</Button>
    {draft.sceneId && <a href={mediaUrl(draft.sceneId)}>Télécharger la scène enregistrée</a>}
    {draft.renderTask && <CreativeResult id={draft.renderTask} />}
    {upload.data?.kind === 'image' && <a href={mediaUrl(upload.data.id)}>Ouvrir le rendu enregistré</a>}
    {upload.error && <p role="alert">{upload.error.message}</p>}
    {error && <p role="alert">{error}</p>}</section>
}
