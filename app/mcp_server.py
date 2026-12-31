"""The MCP server: tools that an AI model can use to help a customer.

The chat page uses these tools inside the app. Other MCP clients can use the same tools:

    python -m app.mcp_server     for a client on this computer, over standard input and output
    https://your-app/mcp         for a remote client, if MCP_TOKEN is set
"""

import hmac
from collections.abc import Callable
from typing import Annotated

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from app.orders import OrderError, OrderStatus, OrderStore, Reason, ReturnCheck, ReturnRequest
from app.retrieval import Retriever

INSTRUCTIONS = """Tools for Fernhill Home, an invented appliance shop. Use search_documents for \
policies and manuals. Order tools need the order number and the email address used to buy."""

OrderId = Annotated[str, Field(description="Order number, for example 4521", max_length=20)]
Email = Annotated[str, Field(description="Email address used for the order", max_length=200)]
ProductCode = Annotated[str, Field(description="Product code, for example VC-320", max_length=20)]
ReturnReason = Annotated[Reason, Field(description="Why the customer wants to return the item")]

READ = ToolAnnotations(read_only_hint=True, open_world_hint=False)
WRITE = ToolAnnotations(
    read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=False
)


class Section(BaseModel):
    id: str
    title: str
    heading: str
    text: str
    updated: str


class SearchResults(BaseModel):
    sections: list[Section]


def create_server(get_retriever: Callable[[], Retriever], orders: OrderStore) -> MCPServer:
    mcp = MCPServer("Fernhill Home", version="1.0.0", instructions=INSTRUCTIONS)

    def answer(function, *args):
        """Turn an expected problem into a message the model can pass on."""
        try:
            return function(*args)
        except OrderError as error:
            raise ToolError(str(error)) from error

    @mcp.tool(title="Search documents", annotations=READ)
    def search_documents(
        query: Annotated[
            str, Field(description="A full question in plain English", min_length=3, max_length=300)
        ],
    ) -> SearchResults:
        """Search the shop's policies and product manuals. Returns the five closest sections,
        which may not contain the answer."""
        found = get_retriever().retrieve(query)
        return SearchResults(
            sections=[
                Section(
                    id=r.chunk.id,
                    title=r.chunk.title,
                    heading=r.chunk.heading,
                    text=r.chunk.text,
                    updated=r.chunk.updated,
                )
                for r in found.selected
            ]
        )

    @mcp.tool(title="Get order status", annotations=READ)
    def get_order_status(order_id: OrderId, email: Email) -> OrderStatus:
        """Get one order: delivery dates, items, refund, and the last day to return it."""
        return answer(orders.status, order_id, email)

    @mcp.tool(title="Check a return", annotations=READ)
    def check_return(
        order_id: OrderId, email: Email, product_code: ProductCode, reason: ReturnReason
    ) -> ReturnCheck:
        """Check if an item can be returned, what the return costs and the expected refund.
        Changes nothing."""
        return answer(orders.check_return, order_id, email, product_code, reason)

    @mcp.tool(title="Request a return", annotations=WRITE)
    def request_return(
        order_id: OrderId, email: Email, product_code: ProductCode, reason: ReturnReason
    ) -> ReturnRequest:
        """Send a return request to the shop's staff, who approve or decline it. Use only after
        the customer has clearly asked to return the item."""
        return answer(orders.request_return, order_id, email, product_code, reason)

    return mcp


class BearerToken:
    """Lets a request reach /mcp only with the right token."""

    def __init__(self, app, token: str):
        self.app, self.expected = app, f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/mcp":
            given = dict(scope["headers"]).get(b"authorization", b"")
            if not hmac.compare_digest(given, self.expected):
                headers = [(b"www-authenticate", b"Bearer"), (b"content-type", b"application/json")]
                await send({"type": "http.response.start", "status": 401, "headers": headers})
                body = b'{"detail": "A valid MCP token is required."}'
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


def http_app(mcp: MCPServer, token: str) -> BearerToken:
    app = mcp.streamable_http_app(
        stateless_http=True,
        json_response=True,
        # The host check protects servers that trust anyone on the local network. Here every
        # request needs a token instead, and the public host name is not known in advance.
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    return BearerToken(app, token)


def main() -> None:
    from app.config import get_settings
    from app.main import build_retriever

    settings = get_settings()
    retriever = build_retriever(settings)
    create_server(lambda: retriever, OrderStore(settings.demo_reset_seconds)).run()


if __name__ == "__main__":
    main()
