import { useState } from 'react'
import { Outlet } from 'react-router'
import { useDraft } from '../media/draft'
import { INITIAL_ASK, INITIAL_RAW, INITIAL_READ, type SearchContext } from './context'

/** Layout of the Search module: the state its spaces share. Each page draws its own header. */
export function SearchPage() {
  const [ask, setAskState] = useDraft('sia.search.ask', INITIAL_ASK)
  const [raw, setRawState] = useState(INITIAL_RAW)
  const [read, setReadState] = useState(INITIAL_READ)

  const context: SearchContext = {
    ask,
    setAsk: (patch) => {
      setAskState((v) => ({ ...v, ...patch }))
    },
    raw,
    setRaw: (patch) => {
      setRawState((v) => ({ ...v, ...patch }))
    },
    read,
    setRead: (patch) => {
      setReadState((v) => ({ ...v, ...patch }))
    },
  }
  return <Outlet context={context} />
}
