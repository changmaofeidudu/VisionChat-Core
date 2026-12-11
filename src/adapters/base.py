from abc import ABC, abstractmethod

class BasePlatformAdapter(ABC):
    @abstractmethod
    def candidates(self):
        """Return visible eligible contacts with their unread counts and row positions."""

    @abstractmethod
    def process(self, name, candidate, store, settings, send):
        """Handle one contact while it is safe to interact."""
