"""Who may see what.

Every document has an access level, and every user has a role. A role can read a document
when the role's rank is at least the document's rank. Offices narrow it further: a document
for London only is not shown to someone in Austin, because it would give them the wrong answer.

These rules live in code, not in the prompt. Later steps apply them inside the database query,
so text a user may not see never reaches Claude.
"""

from typing import Literal

Role = Literal["employee", "manager", "hr"]
Access = Literal["everyone", "manager", "hr"]
Office = Literal["all", "austin", "london"]

ROLES: tuple[Role, ...] = ("employee", "manager", "hr")
ACCESS_LEVELS: tuple[Access, ...] = ("everyone", "manager", "hr")
OFFICES: tuple[Office, ...] = ("all", "austin", "london")

_ROLE_RANK = {"employee": 0, "manager": 1, "hr": 2}
_ACCESS_RANK = {"everyone": 0, "manager": 1, "hr": 2}


def can_read(role: Role, access: Access) -> bool:
    """True when a user with this role may read content with this access level."""
    return _ROLE_RANK[role] >= _ACCESS_RANK[access]


def readable_levels(role: Role) -> list[Access]:
    """The access levels this role may read, for use in a SQL filter."""
    return [a for a in ACCESS_LEVELS if can_read(role, a)]


def office_matches(user_office: str, doc_office: Office) -> bool:
    """True when a document applies to the user's office.

    HR sees every office's documents, so this is only used to pick the right version of a
    policy for an employee, not as a security rule.
    """
    return doc_office == "all" or doc_office == user_office
