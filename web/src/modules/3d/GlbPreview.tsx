import { useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { AmbientLight, Box3, Color, DirectionalLight, LoadingManager, PerspectiveCamera, Scene, Vector3, WebGLRenderer } from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js'
import { Notice } from '../../ui/Notice'
import { mediaUrl } from '../media/api'
import { clear } from './dispose'
import s from './Model3d.module.css'

const HEIGHT = 360

/** Orbit view of a GLB of the media library. Shows a message instead when WebGL or the file is unavailable. */
export function GlbPreview({ mediaId }: { mediaId: string }) {
  const { t } = useTranslation()
  const canvas = useRef<HTMLCanvasElement>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    const el = canvas.current
    if (!el) return
    let renderer: WebGLRenderer
    try { renderer = new WebGLRenderer({ canvas: el, antialias: true }) }
    catch { /* oxlint-disable-next-line react/set-state-in-effect -- report failure to initialize an external renderer */
      setError(t('model3d.preview.noWebgl')); return }
    const scene = new Scene()
    scene.background = new Color(0x282c32)
    const model = new Scene()
    scene.add(model, new AmbientLight(0xffffff, 1.3))
    const light = new DirectionalLight(0xffffff, 2)
    light.position.set(4, 6, 4)
    scene.add(light)
    const camera = new PerspectiveCamera(42, 2, .01, 1000)
    const controls = new OrbitControls(camera, el)
    const resize = new ResizeObserver(() => {
      const width = el.clientWidth || 640
      renderer.setSize(width, HEIGHT, false)
      camera.aspect = width / HEIGHT
      camera.updateProjectionMatrix()
    })
    resize.observe(el)
    renderer.setAnimationLoop(() => { controls.update(); renderer.render(scene, camera) })

    const abort = new AbortController()
    const manager = new LoadingManager()
    manager.setURLModifier(url => {
      if (!url.startsWith('blob:')) throw Error(t('model3d.preview.external'))
      return url
    })
    void (async () => {
      try {
        const response = await fetch(mediaUrl(mediaId), { signal: abort.signal })
        if (!response.ok) throw Error(t('model3d.preview.loadFailed'))
        const gltf = await new GLTFLoader(manager).parseAsync(await response.arrayBuffer(), '')
        if (abort.signal.aborted) { clear(gltf.scene); return }
        model.add(gltf.scene)
        // Frame the whole model, seen from a corner.
        const box = new Box3().setFromObject(gltf.scene)
        const center = box.getCenter(new Vector3())
        const radius = Math.max(box.getSize(new Vector3()).length() / 2, 1e-3)
        const distance = radius / Math.sin((camera.fov * Math.PI) / 360)
        camera.near = distance / 100
        camera.far = distance * 100
        camera.position.copy(center).addScaledVector(new Vector3(1, .7, 1).normalize(), distance)
        camera.updateProjectionMatrix()
        controls.target.copy(center)
        controls.update()
      } catch (e) {
        if (!abort.signal.aborted) setError(e instanceof Error && e.message ? e.message : t('model3d.preview.loadFailed'))
      }
    })()

    return () => {
      abort.abort()
      renderer.setAnimationLoop(null)
      resize.disconnect()
      controls.dispose()
      clear(model)
      renderer.dispose()
    }
  }, [mediaId, t])

  return (
    <div className={s.preview}>
      <canvas ref={canvas} aria-label={t('model3d.preview.label')} style={{ width: '100%', height: HEIGHT }} />
      {error && <Notice tone="warn" alert>{error}</Notice>}
    </div>
  )
}
