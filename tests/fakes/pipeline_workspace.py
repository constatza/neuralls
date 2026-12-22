"""In-memory ``PipelineWorkspace``: the checkout's files as a dict."""

from __future__ import annotations

from dataclasses import dataclass, field

from neuralls.domain.pipeline.paths import RepoPath


@dataclass(slots=True)
class InMemoryPipelineWorkspace:
    files: dict[RepoPath, str] = field(default_factory=dict)

    def read(self, path: RepoPath) -> str | None:
        return self.files.get(path)

    def write(self, path: RepoPath, text: str) -> None:
        self.files[path] = text

    def delete(self, path: RepoPath) -> None:
        del self.files[path]

    def files_under(self, directory: RepoPath) -> tuple[RepoPath, ...]:
        return tuple(
            sorted(
                (path for path in self.files if path.path.is_relative_to(directory.path)),
                key=RepoPath.render,
            )
        )
