# Shared research downloads

Use `192.168.203.99` for large external data and checkpoint downloads. Write directly to the common `project-root/` mount so inference and training hosts can consume the same files. Keep partial transfers under the current run, verify checksums before publishing readiness, and use `.97`/`.98` for existing GPU queues.
