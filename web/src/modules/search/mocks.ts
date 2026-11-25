import { http, HttpResponse, type HttpHandler } from 'msw'
import type { TaskInfo } from '../../api/types'
import { db } from '../../mocks/db'
import { guarded, noContent, nowIso, problem } from '../media/mocks'
import { hueOf } from '../media/util'
import type {
  FetchedPage,
  FetchRequest,
  RawQueryRequest,
  PageStatus,
  RawResult,
  Research,
  ResearchRequest,
  ResearchSource,
  TracePage,
  SearchHealth,
  SearchMode,
  SearchSettings,
  SourceKind,
} from './api'

// ---- Content: three questions with their pages and answers ----

/** A page of the web as the mock knows it: what a search returns, and (when `read` and numbered) what an answer is written from. */
interface SeedPage {
  url: string
  title: string
  domain: string
  kind: SourceKind
  status: PageStatus
  rendered: boolean
  sourceIndex: number | null
  snippet: string
  pdf: boolean
  kb: number
}

interface Seed {
  q: RegExp
  question: string
  pages: SeedPage[]
  answers: Record<SearchMode, string>
}

const P = (domain: string, path: string, title: string, kind: SourceKind, status: 'read' | 'skipped', n: number | null, snippet: string, o: { reason?: string; js?: boolean; pdf?: boolean; kb?: number } = {}): SeedPage => ({
  url: `https://${domain}${path}`,
  title,
  domain,
  kind,
  status: status === 'read' ? 'read' : (({ robots: 'skipped_robots', blocked: 'blocked', tooBig: 'too_big' }) as Record<string, PageStatus>)[o.reason ?? ''] ?? 'error',
  rendered: o.js ?? false,
  sourceIndex: n,
  snippet,
  pdf: o.pdf ?? false,
  kb: o.kb ?? 40 + (hueOf(domain) % 90),
})

const BALANCED = `## En bref

Sur une seule carte de 24 Go, un modèle de 30 milliards de paramètres n’est utilisable qu’en 4 bits : les poids occupent environ 17 à 19 Go [1], et le reste de la mémoire sert au cache KV [1][6].

## Quand choisir l’un ou l’autre

- **Un seul utilisateur, démarrage rapide :** llama.cpp, plus simple et moins gourmand en réglages [2][5].
- **Plusieurs utilisateurs en parallèle :** vLLM, dont le batching continu augmente le débit global [3][4].
- **Formats de quantification :** AWQ ou GPTQ côté vLLM, GGUF côté llama.cpp [2][3].

Dans votre cas, avec une seule carte et un usage personnel, la différence se jouera surtout sur la longueur de contexte maximale et sur le temps de chargement du modèle.

## Points de vigilance

Les débits mesurés dépendent de la carte, du pilote et de la taille du contexte [6][7]. Plusieurs retours d’expérience signalent une mémoire saturée au-delà de 16 000 jetons de contexte [7].`

const SKY = `## En bref

Le ciel rougit au coucher du soleil à cause de la diffusion de la lumière dans l’atmosphère. La lumière bleue est bien plus diffusée que la rouge [1][3] : quand le soleil est bas, ses rayons traversent une couche d’air plus épaisse, et il ne reste presque que de l’orangé et du rouge [1][2].

Les poussières, les fumées et les aérosols renforcent souvent ces teintes [2].`
const FIREWALL = `## En bref

Avec nftables, on crée une table \`inet filter\` et une chaîne \`input\` dont la politique par défaut est \`drop\`, puis on autorise le trafic déjà établi, la boucle locale et les seuls ports utiles [1].

- **SSH :** ne l’ouvrir que depuis le réseau local quand c’est possible [2][3].
- **Ordre des règles :** placer \`ct state established,related accept\` en premier [1].

Gardez une seconde session ouverte pendant les essais pour ne pas vous enfermer dehors.`

const SKY_SEED: Seed = {
  q: /ciel|coucher|soleil/i,
  question: 'Pourquoi le ciel devient-il rouge au coucher du soleil ?',
  pages: [
    P('sciences-pour-tous.fr', '/ciel-rouge-couchant', 'Pourquoi le ciel est bleu le jour et rouge au couchant', 'web', 'read', 1, 'La lumière bleue est bien plus diffusée par l’air que la rouge. Au coucher du soleil, la lumière traverse une couche d’atmosphère plus épaisse : il ne reste presque que de l’orangé et du rouge.'),
    P('meteo-optique.org', '/aerosols-couchers', 'Poussières, fumées et couchers de soleil colorés', 'web', 'read', 2, 'Les poussières et les aérosols renforcent souvent les teintes orangées et rouges du crépuscule.'),
    P('observatoire-media.fr', '/dossiers/ciel', 'Dossier : les couleurs du ciel', 'web', 'skipped', null, 'Dossier sur les couleurs du ciel.', { reason: 'robots' }),
    P('preprints-atmo.org', '/pdf/diffusion-rayleigh.pdf', 'Diffusion atmosphérique en fonction de la longueur d’onde', 'academic', 'read', 3, 'L’intensité diffusée varie comme l’inverse de la puissance quatrième de la longueur d’onde.', { pdf: true, kb: 402 }),
    P('astro-forum.fr', '/t/couleur-couchant', 'Pourquoi mon coucher de soleil est-il violet ?', 'discussions', 'read', null, 'Discussion sur les couleurs inhabituelles.', { js: true }),
  ],
  answers: { speed: SKY, balanced: SKY, quality: SKY },
}

const FIREWALL_SEED: Seed = {
  q: /nftables|pare-feu|firewall/i,
  question: 'Comment configurer un pare-feu nftables sur un serveur domestique ?',
  pages: [
    P('wiki-reseau.fr', '/nftables-bases', 'nftables : tables, chaînes et règles pour débuter', 'web', 'read', 1, 'Une configuration minimale crée une table inet, une chaîne input avec la politique drop, puis autorise le trafic déjà établi, la boucle locale et les ports voulus.'),
    P('admin-sys.dev', '/pare-feu-maison', 'Un pare-feu pour son serveur domestique : exemple commenté', 'web', 'read', 2, 'Limiter l’accès SSH au réseau local réduit fortement les tentatives de connexion venues d’Internet.'),
    P('securite-pratique.org', '/durcissement', 'Durcir un serveur Linux : liste de contrôle', 'web', 'skipped', null, 'Liste de contrôle de durcissement.', { reason: 'robots' }),
    P('forum.sysadmin-fr.org', '/t/nftables-ssh', 'nftables : je me suis enfermé dehors !', 'discussions', 'read', 3, 'Testez toujours les règles depuis une seconde session, ou avec un retour automatique à l’ancienne configuration.', { js: true }),
    P('blog-reseaux.fr', '/ufw-ou-nft', 'ufw ou nftables ?', 'web', 'read', null, 'Comparaison de deux outils de pare-feu.'),
  ],
  answers: { speed: FIREWALL, balanced: FIREWALL, quality: FIREWALL },
}

const VLLM_SEED: Seed = {
  q: /./,
  question: 'Faut-il choisir vLLM ou llama.cpp pour servir un modèle de 30 milliards de paramètres sur une carte de 24 Go ?',
  pages: [
    P('guide-inference.dev', '/30b-sur-24-go', 'Servir un modèle de 30 milliards de paramètres sur 24 Go : quantification et cache KV', 'web', 'read', 1, 'En 4 bits, un modèle de 30 milliards de paramètres occupe entre 17 et 19 Go de mémoire. Il reste de quoi loger le cache KV pour un contexte de quelques milliers de jetons.'),
    P('llamacpp-notes.org', '/gguf-et-offload', 'llama.cpp : formats GGUF et déchargement partiel vers le processeur', 'web', 'read', 2, 'Les couches qui ne tiennent pas en mémoire vidéo peuvent être déchargées vers le processeur, au prix d’un débit réduit.'),
    P('labo-ia.fr', '/vllm-ou-llamacpp', 'vLLM ou llama.cpp : choisir selon l’usage', 'web', 'read', 3, 'vLLM charge les poids AWQ et GPTQ ; llama.cpp lit les fichiers GGUF. Le premier vise le débit, le second la simplicité de mise en route.', { js: true }),
    P('boutique-gpu.fr', '/guide-achat', 'Guide d’achat : quelle carte graphique pour l’IA locale ?', 'web', 'skipped', null, 'Comparatif de cartes graphiques et de leur mémoire vidéo.', { reason: 'robots' }),
    P('preprints-ia.org', '/pdf/prepub-0417.pdf', 'Gestion paginée du cache KV pour le service de grands modèles de langage', 'academic', 'read', 4, 'Le batching continu et la gestion paginée du cache multiplient le débit par 2 à 4 quand de nombreuses requêtes arrivent en même temps.', { pdf: true, kb: 812 }),
    P('perf-notes.io', '/latence-24-go', 'Latence au premier jeton : mesures sur une carte de 24 Go', 'web', 'read', 5, 'Pour une seule requête à la fois, llama.cpp démarre plus vite et demande moins de configuration.'),
    P('forum-hardware.net', '/fil/4821', 'Quel moteur pour un 30B en local ?', 'discussions', 'skipped', null, 'Fil de discussion sur le choix d’un moteur d’inférence.', { reason: 'blocked' }),
    P('gpu-bench.io', '/bancs-debit', 'Bancs d’essai de débit selon la carte et le pilote', 'web', 'read', 6, 'Les débits mesurés dépendent fortement de la carte, du pilote et de la taille du contexte.'),
    P('archive-datasets.io', '/mesures-complet.pdf', 'Jeux de mesures : archive complète', 'academic', 'skipped', null, 'Archive de mesures de performance.', { reason: 'tooBig', kb: 49152, pdf: true }),
    P('forum.local-llm.org', '/t/412', 'Retour d’expérience : un 30B en Q4 sur une 24 Go', 'discussions', 'read', 7, 'Au-delà de 16 000 jetons de contexte, le cache KV occupe presque toute la mémoire restante et le chargement échoue.', { js: true }),
    P('discussions.ia-pratique.fr', '/t/88', 'vLLM : mémoire saturée avec un long contexte', 'discussions', 'read', 8, 'Il faut réduire la taille maximale du contexte ou la part de mémoire réservée au cache.'),
    P('archives-forum.net', '/t/2290', 'Vieux fil : llama.cpp en 2023', 'discussions', 'skipped', null, 'Discussion ancienne sur llama.cpp.', { reason: 'robots' }),
    P('comparatif-moteurs.blog', '/2025/vllm-llamacpp', 'Comparatif des moteurs d’inférence', 'web', 'read', null, 'Tour d’horizon des moteurs d’inférence locaux.'),
    P('tutoriels-gpu.fr', '/serveur-llm-maison', 'Monter un serveur LLM à la maison', 'web', 'read', null, 'Pas à pas pour installer un serveur de modèles.'),
  ],
  answers: {
    speed: `## En bref

Un modèle de 30 milliards de paramètres ne tient sur 24 Go qu’en quantification 4 bits : les poids occupent environ 17 à 19 Go [1], ce qui laisse peu de place au cache KV [1][5].

**llama.cpp** lit les fichiers GGUF et peut décharger des couches vers le processeur [2][3]. **vLLM** vise le débit avec plusieurs requêtes en parallèle [3][4].

Pour un seul utilisateur, llama.cpp est le plus simple à mettre en route : démarrage rapide, peu de réglages [5].`,
    balanced: BALANCED,
    quality: `${BALANCED.split('\n\n## Points de vigilance')[0] ?? ''}

## Recommandation pour une carte de 24 Go

Commencez par llama.cpp avec un fichier GGUF en 4 bits : c’est la voie la plus courte vers un service qui tourne [1][2][5]. Passez à vLLM si plusieurs personnes ou applications interrogent le modèle en même temps [3][4][8].

## Réglages à surveiller

- La taille maximale du contexte, qui détermine la part de mémoire réservée au cache KV [1][7][8].
- La part de mémoire que vLLM réserve au cache : trop haute, elle provoque des erreurs de mémoire [8].
- Le nombre de couches déchargées vers le processeur avec llama.cpp : chaque couche déchargée coûte du débit [2].

## Points de vigilance

Les débits mesurés dépendent de la carte, du pilote et de la taille du contexte [6][7]. Plusieurs retours d’expérience signalent une mémoire saturée au-delà de 16 000 jetons de contexte [7].`,
  },
}

const SEEDS = [SKY_SEED, FIREWALL_SEED, VLLM_SEED]

const seedFor = (question: string) => SEEDS.find((x) => x.q.test(question)) ?? VLLM_SEED

const DOC = `## Servir un modèle de 30 milliards de paramètres sur 24 Go

En quantification 4 bits, un modèle de 30 milliards de paramètres occupe entre 17 et 19 Go de mémoire. Il reste alors de quoi loger le cache KV pour un contexte de quelques milliers de jetons.

### Ce qui occupe la mémoire

- **Les poids du modèle :** de 17 à 19 Go en 4 bits.
- **Le cache KV :** il grandit avec la longueur du contexte et le nombre de requêtes simultanées.
- **Les tampons de calcul :** quelques centaines de Mo, selon le moteur.

### Réglages utiles

Réduisez la taille maximale du contexte si la mémoire est saturée. Ne déchargez des couches vers le processeur qu’en dernier recours : chaque couche déchargée coûte du débit.`

// ---- State ----

/** What a research is written from, at most, per mode (`ModeProfile.Pages` of the brain). */
const SOURCES_BY_MODE: Record<SearchMode, number> = { speed: 5, balanced: 9, quality: 10 }
/** Pages the pipeline deals with and queries it sends, per mode. */
const PAGES_BY_MODE: Record<SearchMode, number> = { speed: 6, balanced: 10, quality: 14 }
const QUERIES_BY_MODE: Record<SearchMode, number> = { speed: 2, balanced: 3, quality: 4 }

interface Stored {
  id: string
  sessionRootId?: string
  taskId: string
  question: string
  mode: SearchMode
  sources: SourceKind[]
  instructions: string | null
  createdAt: string
  /** What the pipeline produces; revealed when the task succeeds. */
  answer: string
  references: ResearchSource[]
  warnings: string[]
  timings: Record<string, number>
  /** The searches sent and the pages dealt with, in the order the pipeline meets them. */
  queries: { text: string; engine: string; resultCount: number }[]
  pages: TracePage[]
  /** The error of a failed task. */
  failure: string | null
}

export interface SearchMock {
  researches: Stored[]
  health: SearchHealth
  settings: SearchSettings
  /** Engines SearXNG has enabled. */
  engines: string[]
  /** Bodies received, by route. */
  calls: { research: ResearchRequest[]; query: RawQueryRequest[]; fetch: FetchRequest[] }
  /** The next `/fetch` answers with this HTTP status. */
  fetchFailure: number | null
  /** `POST /api/search/query` answers with this HTTP status. */
  queryFailure: number | null
  /** `POST /api/search/research` answers 429. */
  tooMany: boolean
  counter: number
}

const ENGINES = ['bing', 'brave', 'duckduckgo', 'github', 'google', 'reddit', 'stackoverflow', 'wikipedia', 'arxiv']

function createSearchMock(): SearchMock {
  return {
    researches: [],
    engines: ENGINES,
    health: {
      status: 'ok',
      searxng: { configured: true, reachable: true, error: null, engines: ENGINES },
      browser: { configured: true, reachable: true, state: 'Ready' },
      recentUnresponsiveEngines: [],
      llm: { model: 'glm-5.3-flash', state: 'Ready' },
      tor: { configured: false, reachable: false, error: null },
    },
    settings: { respectRobots: true, requestsPerMinute: 120, hostIntervalMs: 1000, retentionDays: 90, browserEnabled: true },
    calls: { research: [], query: [], fetch: [] },
    fetchFailure: null,
    queryFailure: null,
    tooMany: false,
    counter: 0,
  }
}

// State hangs off the current db object, so resetDb() resets it too.
const states = new WeakMap<object, SearchMock>()

export function searchMock(): SearchMock {
  let st = states.get(db)
  if (!st) {
    st = createSearchMock()
    states.set(db, st)
  }
  return st
}

/** SearXNG is down, or fails on some engines (the "degraded" notice). */
export function setSearxng(state: 'ok' | 'down'): void {
  const h = searchMock().health
  h.searxng.reachable = state === 'ok'
  h.searxng.error = state === 'ok' ? null : 'connection refused'
  h.status = state === 'ok' ? 'ok' : 'degraded'
}

export function setUnresponsive(engines: string[]): void {
  searchMock().health.recentUnresponsiveEngines = engines
}

export function setBrowser(state: 'ok' | 'down' | 'absent'): void {
  const h = searchMock().health
  h.browser = { configured: state !== 'absent', reachable: state === 'ok', state: state === 'ok' ? 'Ready' : state === 'down' ? 'Unreachable' : 'NotConfigured' }
}

export function setLlm(state: SearchHealth['llm']['state']): void {
  searchMock().health.llm = { model: state === 'Unavailable' ? null : 'glm-5.3-flash', state }
}

/** The Tor proxy: 'ok' when the proxy answers, 'down' when it does not, 'off' when nothing is configured. */
export function setTor(state: 'ok' | 'down' | 'off'): void {
  const st = searchMock().health.tor ?? { configured: false, reachable: false, error: null }
  if (state === 'off') st.configured = false
  else if (state === 'down') {
    st.configured = true
    st.reachable = false
    st.error = 'connection refused'
  } else {
    st.configured = true
    st.reachable = true
    st.error = null
  }
  searchMock().health.tor = st
}

const citedIn = (answer: string) => new Set([...answer.matchAll(/\[(\d{1,4}(?:\s*[,;]\s*\d{1,4})*)\]/g)].flatMap((m) => (m[1] ?? '').split(/[,;]/).map(Number)))

/** What the pipeline would have produced for a question: the answer, the pages it was written from, the warnings and the timings. */
function build(request: ResearchRequest, id: string, taskId: string): Stored {
  const seed = seedFor(request.question)
  const answer = seed.answers[request.mode]
  const read = seed.pages.filter((p) => p.status === 'read')
  const top = Math.max(0, ...read.map((p) => p.sourceIndex ?? 0))
  let next = top
  const numbered = read.map((p) => ({ p, index: p.sourceIndex ?? ++next })).sort((a, b) => a.index - b.index)
  const cited = citedIn(answer)
  const references = numbered.slice(0, SOURCES_BY_MODE[request.mode]).map(({ p, index }): ResearchSource => ({ index, title: p.title, url: p.url, snippet: p.snippet, cited: cited.has(index), rendered: p.rendered, kind: p.pdf ? 'pdf' : 'html', contentType: p.pdf ? 'application/pdf' : 'text/html' }))
  const numberOf = new Map(references.map((x) => [x.url, x.index]))
  const pages = seed.pages.filter((p, i) => i < PAGES_BY_MODE[request.mode] || numberOf.has(p.url)).map((p): TracePage => ({
    index: numberOf.get(p.url) ?? null,
    url: p.url,
    title: p.title,
    domain: p.domain,
    status: p.status,
    rendered: p.rendered,
    bytes: p.status === 'read' ? p.kb * 1024 : null,
    ms: 500 + (hueOf(p.domain) % 25) * 100,
    at: nowIso(),
  }))
  const queries = [request.question.slice(0, 70), `${request.question.split(' ').slice(0, 4).join(' ')} guide`, `${request.question.split(' ').slice(-3).join(' ')} comparatif`, `${request.question.split(' ')[1] ?? 'moteur'} mémoire`]
    .slice(0, QUERIES_BY_MODE[request.mode])
    .map((text) => ({ text, engine: 'google, duckduckgo', resultCount: 18 + (hueOf(text) % 14) }))
  const sourced = answer.split(/\n\n/).filter((x) => !x.startsWith('#') && x.length >= 60)
  const warnings = [
    ...sourced.flatMap((x, i) => (/\[\d/.test(x) ? [] : [`Paragraph ${String(i + 1)} has no source.`])),
    ...(request.mode === 'balanced' ? ['Citations of unknown sources were removed: [9].', '2 of 8 pages could not be read (boutique-gpu.fr: Blocked by robots.txt; forum-hardware.net: HTTP 403).'] : []),
  ]
  return {
    id,
    taskId,
    question: request.question,
    mode: request.mode,
    sources: request.sources,
    instructions: request.instructions ?? null,
    createdAt: nowIso(),
    answer,
    references,
    warnings,
    timings: { plan: 2100, search: 3400, read: 41_000, rank: 40, write: 21_000, total: 196_000 },
    queries,
    pages,
    failure: null,
  }
}

/** Adds a research and its brain task. `progress` is where the task stands (0..100). */
export function addResearch(
  over: Partial<ResearchRequest> & { progress?: number; state?: TaskInfo['state']; failure?: string; ageMinutes?: number; total?: number } = {},
): { research: Stored; task: TaskInfo } {
  const st = searchMock()
  const n = ++st.counter
  const request: ResearchRequest = {
    question: over.question ?? VLLM_SEED.question,
    mode: over.mode ?? 'balanced',
    sources: over.sources ?? ['web', 'academic', 'discussions'],
    ...(over.instructions && { instructions: over.instructions }),
  }
  const research = build(request, `00000000-0000-4000-8000-${String(n).padStart(12, '0')}`, `00000000-0000-4000-9000-${String(n).padStart(12, '0')}`)
  if (over.ageMinutes !== undefined) research.createdAt = new Date(Date.now() - over.ageMinutes * 60_000).toISOString()
  if (over.failure) research.failure = over.failure
  if (over.total !== undefined) research.timings = { ...research.timings, total: over.total * 1000 }
  const state = over.state ?? 'Running'
  const progress = over.progress ?? (state === 'Succeeded' ? 100 : 0)
  const task: TaskInfo = {
    id: research.taskId,
    module: 'search',
    kind: 'research',
    priority: 'Interactive',
    state,
    progressDone: progress,
    progressTotal: 100,
    stage: stageAt(research, progress),
    createdAt: research.createdAt,
    ...(state !== 'Queued' && { startedAt: research.createdAt }),
    ...(state === 'Succeeded' || state === 'Failed' || state === 'Cancelled' ? { endedAt: new Date(new Date(research.createdAt).getTime() + (over.total ?? 196) * 1000).toISOString() } : {}),
  }
  st.researches.push(research)
  db.tasks.push(task)
  return { research, task }
}

/** The stage name the brain reports at this progress: plan, search, "read n/N", write, done. */
function stageAt(r: Stored, pct: number): string {
  const total = Math.max(1, r.references.length)
  if (pct < 15) return 'plan'
  if (pct < 20) return 'search'
  if (pct < 75) return `read ${String(Math.min(total, Math.max(0, Math.floor(((pct - 20) / 50) * total))))}/${String(total)}`
  return pct < 100 ? 'write' : 'done'
}

/** Dev stream: the task advanced, tell its stage. */
export function searchTaskTick(t: TaskInfo): void {
  if (t.module !== 'search') return
  const r = searchMock().researches.find((x) => x.taskId === t.id)
  if (r) t.stage = stageAt(r, (t.progressDone / t.progressTotal) * 100)
}

/** `ResearchDto` as the brain returns it: the answer and the sources only once the task has succeeded. */
export function viewOf(r: Stored): Research {
  const t = db.tasks.find((x) => x.id === r.taskId)
  const state = t?.state ?? 'Succeeded'
  const full = state === 'Succeeded'
  const pct = full || !t ? 100 : (t.progressDone / t.progressTotal) * 100
  // The trace fills as the task advances: queries answered from 15 %, pages from 20 % to 70 %, then the pages are numbered.
  const queries = pct < 15 ? [] : r.queries.filter((_q, i) => full || pct >= 15 + ((i + 1) * 5) / r.queries.length)
  const seen = full ? r.pages.length : pct < 20 ? 0 : Math.min(r.pages.length, Math.floor(((pct - 20) / 50) * r.pages.length))
  const numbered = full || pct >= 70
  const pages = r.pages.slice(0, seen).map((p) => (numbered ? p : { ...p, index: null }))
  const partial = !full && pct >= 75 ? r.answer.slice(0, Math.floor(r.answer.length * Math.min(1, (pct - 75) / 25))) : ''
  return {
    id: r.id,
    sessionRootId: r.sessionRootId ?? null,
    question: r.question,
    mode: r.mode,
    sources: r.sources,
    instructions: r.instructions,
    language: full ? 'fr' : null,
    state,
    taskId: r.taskId,
    answer: full ? r.answer : null,
    references: full ? r.references : [],
    warnings: full ? r.warnings : [],
    timings: full ? r.timings : {},
    trace: { queries: queries.map((q) => ({ ...q, at: r.createdAt })), pages },
    partialAnswer: partial === '' ? null : partial,
    createdAt: r.createdAt,
    endedAt: t?.endedAt ?? null,
    error: state === 'Failed' ? (r.failure ?? 'The language model failed to start: no model is ready.') : null,
  }
}

const PRIVATE_HOST = /^(localhost|127\.|10\.|192\.168\.|169\.254\.|172\.(1[6-9]|2\d|3[01])\.|\[::1\]|0\.0\.0\.0)|\.(local|internal|lan)$/

const FETCH_ERRORS: Record<number, string> = {
  400: 'The address is not allowed.',
  403: 'The site forbids robots from reading this page (robots.txt).',
  413: 'The page is larger than the maximum size.',
  429: 'Too many requests: slow down.',
  502: 'The site did not answer correctly.',
  504: 'The site took too long to answer.',
}

function rawResults(query: string, categories: SourceKind[]): RawResult[] {
  const seed = seedFor(query)
  const others = SEEDS.filter((x) => x !== seed).flatMap((x) => x.pages.slice(0, 2))
  return [...seed.pages, ...others]
    .filter((p) => categories.includes(p.kind))
    .map((p, i) => ({ title: p.title, url: p.url, snippet: p.snippet, engine: ENGINES[hueOf(p.domain) % ENGINES.length] ?? 'google', publishedDate: i % 3 === 0 ? '2025-03-14T00:00:00Z' : null }))
}

export const searchHandlers: HttpHandler[] = [
  http.get('/api/search/health', () => (db.session ? HttpResponse.json(searchMock().health) : problem(401, 'Unauthorized'))),

  http.get('/api/search/settings', () => {
    if (!db.session) return problem(401, 'Unauthorized')
    if (db.session.role !== 'Admin') return problem(403, 'Forbidden')
    const st = searchMock()
    return HttpResponse.json({ settings: st.settings, engines: st.engines })
  }),
  http.put('/api/search/settings', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    if (db.session?.role !== 'Admin') return problem(403, 'Forbidden')
    const body = (await request.json()) as SearchSettings
    if (body.requestsPerMinute < 1 || body.requestsPerMinute > 6000) return problem(400, "'requestsPerMinute' must be between 1 and 6000.")
    searchMock().settings = body
    return HttpResponse.json(body)
  }),

  http.get('/api/search/research', ({ request }) => {
    if (!db.session) return problem(401, 'Unauthorized')
    const limit = Number(new URL(request.url).searchParams.get('limit') ?? 50)
    return HttpResponse.json(
      searchMock()
        .researches.filter((r) => !r.sessionRootId).map(viewOf)
        .sort((a, b) => b.createdAt.localeCompare(a.createdAt))
        .slice(0, limit),
    )
  }),
  http.post('/api/search/research', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const body = (await request.json()) as ResearchRequest
    const st = searchMock()
    if (!body.question.trim()) return problem(400, 'The question is required.')
    if (st.tooMany) return problem(429, 'Too many requests.')
    st.calls.research.push(body)
    const { research } = addResearch({ ...body, state: 'Running' })
    return HttpResponse.json(viewOf(research), { status: 202 })
  }),
  http.get('/api/search/research/:id', ({ params }) => {
    if (!db.session) return problem(401, 'Unauthorized')
    const r = searchMock().researches.find((x) => x.id === params['id'])
    return r ? HttpResponse.json(viewOf(r)) : problem(404, 'Not found')
  }),
  http.get('/api/search/research/:id/session', ({ params }) => {
    if (!db.session) return problem(401, 'Unauthorized')
    const rows = searchMock().researches
    const root = rows.find((r) => r.id === params['id'])
    if (!root) return problem(404, 'Not found')
    const id = root.sessionRootId ?? root.id
    return HttpResponse.json(rows.filter((r) => r.id === id || r.sessionRootId === id).map(viewOf))
  }),
  http.post('/api/search/research/:id/follow-ups', async ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const state = searchMock()
    const root = state.researches.find((r) => r.id === params['id'])
    if (!root) return problem(404, 'Not found')
    const id = root.sessionRootId ?? root.id
    const turns = state.researches.filter((r) => r.id === id || r.sessionRootId === id).map(viewOf)
    if (turns.some((r) => r.state === 'Queued' || r.state === 'Running')) return problem(409, 'A search is already running in this session.')
    const body = (await request.json()) as Pick<ResearchRequest, 'question'> & Partial<ResearchRequest>
    if (!body.question.trim()) return problem(400, 'The question is required.')
    if (state.tooMany) return problem(429, 'Too many requests.')
    const previous = turns.at(-1)
    const input = { question: body.question, mode: body.mode ?? previous?.mode ?? root.mode, sources: previous?.sources ?? root.sources }
    state.calls.research.push(input)
    const { research } = addResearch({ ...input, state: 'Running' })
    research.sessionRootId = id
    return HttpResponse.json(viewOf(research), { status: 202 })
  }),
  http.delete('/api/search/research/:id', ({ request, params }) => {
    const denied = guarded(request)
    if (denied) return denied
    const st = searchMock()
    const r = st.researches.find((x) => x.id === params['id'])
    if (!r) return problem(404, 'Not found')
    const deleted = st.researches.filter((x) => x === r || (!r.sessionRootId && x.sessionRootId === r.id))
    st.researches = st.researches.filter((x) => !deleted.includes(x))
    db.tasks = db.tasks.filter((t) => !deleted.some((x) => x.taskId === t.id))
    return noContent()
  }),

  http.post('/api/search/query', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const st = searchMock()
    const body = (await request.json()) as RawQueryRequest
    st.calls.query.push(body)
    if (st.queryFailure) return problem(st.queryFailure, 'Web search failed.')
    if (!st.health.searxng.reachable) return problem(503, 'Web search is not available: SearXNG is not configured.')
    const results = /zzz/i.test(body.query) ? [] : rawResults(body.query, body.categories)
    // The engines correct a query that misspells a word they know, and suggest the right one.
    const corrections = /capit/i.test(body.query) ? 'capital' : null
    const suggestions = /capit/i.test(body.query) ? ['capital of France', 'capital de la France'] : null
    return HttpResponse.json({
      results: results.slice(0, body.maxResults),
      unresponsiveEngines: st.health.recentUnresponsiveEngines,
      meta: { numberOfResults: 1234, queryDurationMs: 42, corrections, suggestions },
    })
  }),
  http.post('/api/search/fetch', async ({ request }) => {
    const denied = guarded(request)
    if (denied) return denied
    const st = searchMock()
    const body = (await request.json()) as FetchRequest & { render?: boolean }
    st.calls.fetch.push(body)
    let url: URL
    try {
      url = new URL(body.url)
    } catch {
      return problem(400, 'The url must be an absolute http(s) address.')
    }
    if (PRIVATE_HOST.test(url.hostname)) return problem(400, 'The address is not allowed: it points to a private network.')
    if (st.fetchFailure) {
      const status = st.fetchFailure
      st.fetchFailure = null
      return problem(status, FETCH_ERRORS[status] ?? 'Failed.')
    }
    const pdf = /\.pdf$/i.test(url.pathname)
    const rendered = !pdf && (body.render === true || /spa|app/.test(url.hostname + url.pathname))
    if (rendered && !st.health.browser.reachable) return problem(502, 'The page needs JavaScript and the browser is not available.')
    const page: Omit<FetchedPage, 'elapsedMs'> = {
      url: url.href,
      finalUrl: url.href,
      title: pdf ? 'Gestion paginée du cache KV pour le service de grands modèles de langage' : 'Servir un modèle de 30 milliards de paramètres sur 24 Go',
      author: pdf ? 'A. Martin' : null,
      language: 'fr',
      published: pdf ? '2025-04-17T00:00:00Z' : null,
      contentType: pdf ? 'application/pdf' : 'text/html; charset=utf-8',
      rendered,
      truncated: false,
      markdown: DOC,
      bytes: (pdf ? 812 : rendered ? 212 : 84) * 1024,
      pages: pdf ? 12 : null,
      robots: st.settings.respectRobots ? 'allowed' : 'ignored',
    }
    return HttpResponse.json(page)
  }),
]

/** Demo content for `npm run dev:mock` (tests start from an empty history). */
export function seedSearchDemo(): void {
  addResearch({ question: VLLM_SEED.question, mode: 'balanced', state: 'Succeeded', ageMinutes: 120, total: 196 })
  addResearch({ question: SKY_SEED.question, mode: 'speed', state: 'Succeeded', ageMinutes: 27 * 60, total: 71 })
  addResearch({ question: FIREWALL_SEED.question, mode: 'balanced', state: 'Succeeded', ageMinutes: 74 * 60, total: 168 })
  addResearch({ question: 'Comparatif des licences ouvertes pour les modèles de langage', mode: 'quality', state: 'Cancelled', progress: 52, ageMinutes: 100 * 60, total: 133 })
  addResearch({ question: FIREWALL_SEED.question, mode: 'balanced', state: 'Failed', progress: 77, failure: 'The language model failed to start: the engine did not answer.', ageMinutes: 24 * 9 * 60, total: 143 })
}
