/**
 * Compile-time guard, no runtime code: after `npm run gen:api`, every response of the brain that the
 * console models by hand in types.ts must still be assignable to that type (and requests the other way).
 * A rename or a changed shape in the C# DTOs then breaks `npm run build` here instead of a page at runtime.
 */
import type { components } from './schema'
import type * as T from './types'

type Schemas = components['schemas']

/** The OpenAPI document types every integer as `number | string`; the brain only sends numbers. */
type Leaf<S> = number extends S ? Exclude<S, string> : S
type Wire<S> = S extends readonly (infer U)[]
  ? Wire<Leaf<U>>[]
  : S extends object
    ? { [K in keyof S]: Wire<Leaf<S[K]>> }
    : S

type Ok<From, To> = [From] extends [To] ? true : { mismatch: From }
type WithoutScopes<X> = Omit<X, 'scopes'>

export const responses: [
  Ok<Wire<Schemas['SetupState']>, T.SetupState>,
  Ok<Wire<Schemas['AccountDto']>, T.Account>,
  Ok<Wire<Schemas['CurrentUser']>, T.Me>,
  Ok<Wire<Schemas['HostInfo']>, T.HostInfo>,
  Ok<Wire<Schemas['EngineView']>, T.EngineManifestInfo>,
  Ok<Wire<Schemas['SchedulerView']>, T.SchedulerSnapshot>,
  Ok<Wire<Schemas['SchedulerSettings']>, T.SchedulerSettings>,
  Ok<Wire<Schemas['ModuleView']>, T.ModuleInfo>,
  Ok<Wire<Schemas['ProfileView']>, T.Profile>,
  Ok<Wire<Schemas['ModelsView']>, T.ModelsResponse>,
  Ok<Wire<Schemas['ModelView']>, T.ModelInfo>,
  Ok<WithoutScopes<Wire<Schemas['KeyDto']>>, WithoutScopes<T.ApiKeyInfo>>,
  Ok<Wire<Schemas['TaskInfo']>, T.TaskInfo>,
] = [true, true, true, true, true, true, true, true, true, true, true, true, true]

export const requests: [
  Ok<T.Credentials, Schemas['Credentials']>,
  Ok<T.CreateAccountRequest, Schemas['CreateAccountRequest']>,
  Ok<WithoutScopes<T.CreateKeyRequest>, WithoutScopes<Schemas['CreateKeyRequest']>>,
  Ok<T.CreateProfileRequest, Schemas['ProfileBody']>,
  Ok<T.SchedulerSettings, Schemas['SchedulerSettings']>,
] = [true, true, true, true, true]
