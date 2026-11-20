import { useMedia } from '../media/api'
import { StudioLayout } from '../media/StudioLayout'

/** Layout of the 3D module: header and the two spaces, Créer and Bibliothèque. */
export function Model3dLayout() {
  const models = useMedia('model')
  return (
    <StudioLayout
      module="3d"
      context={null}
      tabs={[
        { key: 'create', icon: 'sparkle' },
        { key: 'library', icon: 'folder', count: models.data?.length ?? 0 },
      ]}
    />
  )
}
