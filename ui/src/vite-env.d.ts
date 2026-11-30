/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** The release tag this bundle was built from, stamped by the Containerfile
   *  (the same VERSION the Go stage puts into kit/version). Unset in dev and
   *  in tests. */
  readonly VITE_VERSION?: string;
}
