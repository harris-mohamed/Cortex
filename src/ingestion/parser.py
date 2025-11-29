"""
Obsidian Markdown Parser

Parses Obsidian vault files, extracting:
- Frontmatter (YAML metadata)
- Wiki-links [[link]] and [[link|alias]]
- Tags #tag
- Content with structure preserved
- File metadata (path, timestamps)
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Dict, Any, Optional
import frontmatter


@dataclass
class ObsidianNote:
    """Represents a parsed Obsidian note with all metadata"""

    path: Path
    title: str
    content: str  # Content without frontmatter
    raw_content: str  # Full content including frontmatter

    # Metadata from frontmatter
    frontmatter: Dict[str, Any] = field(default_factory=dict)

    # Extracted Obsidian-specific elements
    wiki_links: List[str] = field(default_factory=list)  # [[link]] targets
    tags: List[str] = field(default_factory=list)  # #tag
    headers: List[str] = field(default_factory=list)  # Section headers

    # File metadata
    created_time: Optional[float] = None
    modified_time: Optional[float] = None

    def __post_init__(self):
        """Extract Obsidian-specific elements after initialization"""
        self._extract_wiki_links()
        self._extract_tags()
        self._extract_headers()

    def _extract_wiki_links(self):
        """Extract wiki-links from content: [[link]] or [[link|alias]]"""
        # Pattern matches [[target]] or [[target|alias]]
        pattern = r'\[\[([^\]|]+)(?:\|[^\]]+)?\]\]'
        matches = re.findall(pattern, self.content)
        self.wiki_links = list(set(matches))  # Remove duplicates

    def _extract_tags(self):
        """Extract tags from content and frontmatter"""
        # Tags from content: #tag or #tag/subtag
        content_tags = re.findall(r'#([\w/]+)', self.content)

        # Tags from frontmatter
        fm_tags = self.frontmatter.get('tags', [])
        if isinstance(fm_tags, str):
            fm_tags = [fm_tags]

        self.tags = list(set(content_tags + fm_tags))

    def _extract_headers(self):
        """Extract markdown headers (# Header, ## Subheader, etc.)"""
        pattern = r'^#{1,6}\s+(.+)$'
        matches = re.findall(pattern, self.content, re.MULTILINE)
        self.headers = matches


class ObsidianParser:
    """Parser for Obsidian markdown files"""

    def __init__(self, vault_path: Path):
        """
        Initialize parser for an Obsidian vault

        Args:
            vault_path: Path to the Obsidian vault directory
        """
        self.vault_path = Path(vault_path)
        if not self.vault_path.exists():
            raise ValueError(f"Vault path does not exist: {vault_path}")

    def parse_file(self, file_path: Path) -> ObsidianNote:
        """
        Parse a single Obsidian markdown file

        Args:
            file_path: Path to the markdown file

        Returns:
            ObsidianNote with parsed content and metadata
        """
        if not file_path.exists():
            raise ValueError(f"File does not exist: {file_path}")

        # Read file with frontmatter support
        with open(file_path, 'r', encoding='utf-8') as f:
            post = frontmatter.load(f)

        # Extract title (from frontmatter, filename, or first H1)
        title = self._extract_title(post, file_path)

        # Get file timestamps
        stat = file_path.stat()

        return ObsidianNote(
            path=file_path,
            title=title,
            content=post.content,
            raw_content=post.content,  # Could include frontmatter if needed
            frontmatter=dict(post.metadata),
            created_time=stat.st_ctime,
            modified_time=stat.st_mtime,
        )

    def parse_vault(self, exclude_patterns: Optional[List[str]] = None) -> List[ObsidianNote]:
        """
        Parse all markdown files in the vault

        Args:
            exclude_patterns: List of glob patterns to exclude (e.g., ['templates/*', '.obsidian/*'])

        Returns:
            List of parsed ObsidianNote objects
        """
        exclude_patterns = exclude_patterns or ['.obsidian/*', 'templates/*']

        notes = []
        for md_file in self.vault_path.rglob('*.md'):
            # Check if file should be excluded
            relative_path = md_file.relative_to(self.vault_path)
            if any(relative_path.match(pattern) for pattern in exclude_patterns):
                continue

            try:
                note = self.parse_file(md_file)
                notes.append(note)
            except Exception as e:
                print(f"Warning: Failed to parse {md_file}: {e}")
                continue

        return notes

    def _extract_title(self, post: frontmatter.Post, file_path: Path) -> str:
        """
        Extract title from frontmatter, first H1, or filename

        Priority:
        1. Frontmatter 'title' field
        2. First H1 header in content
        3. Filename (without extension)

        Args:
            post: Parsed frontmatter post
            file_path: Path to the file

        Returns:
            Extracted title
        """
        # 1. Check frontmatter
        if 'title' in post.metadata:
            return post.metadata['title']

        # 2. Check first H1
        h1_match = re.search(r'^#\s+(.+)$', post.content, re.MULTILINE)
        if h1_match:
            return h1_match.group(1)

        # 3. Use filename
        return file_path.stem

    def get_backlinks(self, notes: List[ObsidianNote]) -> Dict[str, List[str]]:
        """
        Build a backlinks map: for each note, which notes link to it

        Args:
            notes: List of parsed notes

        Returns:
            Dict mapping note titles to list of titles that link to them
        """
        backlinks: Dict[str, List[str]] = {}

        # Create title -> note mapping
        title_to_note = {note.title: note for note in notes}

        for note in notes:
            for link in note.wiki_links:
                # Handle links with headings: [[Note#Heading]] -> Note
                link_target = link.split('#')[0]

                if link_target not in backlinks:
                    backlinks[link_target] = []

                backlinks[link_target].append(note.title)

        return backlinks

    def get_note_by_title(self, notes: List[ObsidianNote], title: str) -> Optional[ObsidianNote]:
        """Find a note by title"""
        for note in notes:
            if note.title == title:
                return note
        return None


def main():
    """Example usage"""
    import sys

    if len(sys.argv) < 2:
        print("Usage: python parser.py <vault_path>")
        sys.exit(1)

    vault_path = Path(sys.argv[1])
    parser = ObsidianParser(vault_path)

    print(f"Parsing vault: {vault_path}")
    notes = parser.parse_vault()

    print(f"\nParsed {len(notes)} notes")

    if notes:
        # Show example note
        note = notes[0]
        print(f"\nExample note: {note.title}")
        print(f"  Path: {note.path}")
        print(f"  Tags: {note.tags}")
        print(f"  Wiki-links: {note.wiki_links}")
        print(f"  Headers: {note.headers[:3]}")  # First 3 headers
        print(f"  Frontmatter: {note.frontmatter}")
        print(f"  Content preview: {note.content[:200]}...")

        # Show backlinks
        backlinks = parser.get_backlinks(notes)
        print(f"\nBacklinks map has {len(backlinks)} entries")


if __name__ == '__main__':
    main()
