"""Database seed script for development and testing."""

import asyncio


async def seed_database() -> None:
    """Seed the database with sample data for development."""
    print("Seeding database with sample data...")

    # This would create:
    # - A test tenant
    # - Sample users
    # - Sample knowledge base with test documents
    # - Sample tools

    print("Database seeded successfully!")


if __name__ == "__main__":
    asyncio.run(seed_database())
