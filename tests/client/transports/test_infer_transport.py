"""Tests for infer_transport function covering all input types and overloads."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from mcp.server.fastmcp import FastMCP as FastMCP1Server
from pydantic import AnyUrl

from fastmcp import FastMCP
from fastmcp.client.transports import (
    FastMCPTransport,
    MCPConfigTransport,
    NodeStdioTransport,
    PythonStdioTransport,
    SSETransport,
    StreamableHttpTransport,
)
from fastmcp.client.transports.inference import infer_transport
from fastmcp.mcp_config import MCPConfig


class TestInferTransportWithClientTransport:
    """Tests for infer_transport when passing an existing ClientTransport."""

    def test_returns_same_transport_instance(self):
        """When passing a ClientTransport, it should be returned unchanged."""
        transport = StreamableHttpTransport("https://example.com/mcp")
        result = infer_transport(transport)
        assert result is transport
        assert isinstance(result, StreamableHttpTransport)

    def test_returns_same_sse_transport(self):
        """SSETransport should be returned unchanged."""
        transport = SSETransport("https://example.com/sse")
        result = infer_transport(transport)
        assert result is transport
        assert isinstance(result, SSETransport)

    def test_returns_same_memory_transport(self):
        """FastMCPTransport should be returned unchanged."""
        mcp = FastMCP("test")
        transport = FastMCPTransport(mcp=mcp)
        result = infer_transport(transport)
        assert result is transport
        assert isinstance(result, FastMCPTransport)


class TestInferTransportWithFastMCPServer:
    """Tests for infer_transport when passing a FastMCP server instance."""

    def test_fastmcp_2x_server_creates_memory_transport(self):
        """FastMCP (2.x) server should create a FastMCPTransport."""
        mcp = FastMCP("test-server")

        @mcp.tool
        def greet(name: str) -> str:
            return f"Hello, {name}!"

        transport = infer_transport(mcp)
        assert isinstance(transport, FastMCPTransport)
        assert transport.server is mcp

    def test_fastmcp_1x_server_creates_memory_transport(self):
        """FastMCP1Server (1.x) should create a FastMCPTransport."""
        mcp = FastMCP1Server("test-server-1x")
        transport = infer_transport(mcp)
        assert isinstance(transport, FastMCPTransport)
        assert transport.server is mcp


class TestInferTransportWithFilePaths:
    """Tests for infer_transport when passing file paths."""

    def test_python_script_path_creates_stdio_transport(self, tmp_path: Path):
        """Path to .py file should create PythonStdioTransport."""
        script_path = tmp_path / "server.py"
        script_path.write_text("print('hello')")

        transport = infer_transport(script_path)
        assert isinstance(transport, PythonStdioTransport)
        assert transport.script_path == script_path.resolve()

    def test_python_script_str_path_creates_stdio_transport(self, tmp_path: Path):
        """str path to .py file should create PythonStdioTransport."""
        script_path = tmp_path / "server.py"
        script_path.write_text("print('hello')")

        transport = infer_transport(str(script_path))
        assert isinstance(transport, PythonStdioTransport)
        assert transport.script_path == script_path.resolve()

    def test_node_script_path_creates_stdio_transport(self, tmp_path: Path):
        """Path to .js file should create NodeStdioTransport."""
        script_path = tmp_path / "server.js"
        script_path.write_text("console.log('hello')")

        transport = infer_transport(script_path)
        assert isinstance(transport, NodeStdioTransport)
        assert transport.script_path == script_path.resolve()

    def test_node_script_str_path_creates_stdio_transport(self, tmp_path: Path):
        """str path to .js file should create NodeStdioTransport."""
        script_path = tmp_path / "server.js"
        script_path.write_text("console.log('hello')")

        transport = infer_transport(str(script_path))
        assert isinstance(transport, NodeStdioTransport)
        assert transport.script_path == script_path.resolve()

    def test_unsupported_script_type_raises(self, tmp_path: Path):
        """Unsupported script type should raise ValueError."""
        script_path = tmp_path / "server.rb"
        script_path.write_text("puts 'hello'")

        with pytest.raises(ValueError, match="Unsupported script type"):
            infer_transport(script_path)

    def test_non_existent_file_treated_as_url(self):
        """Non-existent file path starting with http is treated as URL."""
        transport = infer_transport("http://example.com/mcp")
        assert isinstance(transport, StreamableHttpTransport)


class TestInferTransportWithUrls:
    """Tests for infer_transport when passing URLs."""

    def test_http_url_creates_streamable_http_transport(self):
        """HTTP URL should create StreamableHttpTransport."""
        transport = infer_transport("http://example.com/mcp")
        assert isinstance(transport, StreamableHttpTransport)
        assert transport.url == "http://example.com/mcp"

    def test_https_url_creates_streamable_http_transport(self):
        """HTTPS URL should create StreamableHttpTransport."""
        transport = infer_transport("https://api.example.com/mcp")
        assert isinstance(transport, StreamableHttpTransport)
        assert transport.url == "https://api.example.com/mcp"

    def test_sse_url_creates_sse_transport(self):
        """URL ending with /sse should create SSETransport."""
        transport = infer_transport("https://example.com/sse")
        assert isinstance(transport, SSETransport)
        assert transport.url == "https://example.com/sse"

    def test_sse_url_with_path_creates_sse_transport(self):
        """URL with /sse in path should create SSETransport."""
        transport = infer_transport("https://example.com/mcp/sse")
        assert isinstance(transport, SSETransport)

    def test_sse_url_with_query_creates_sse_transport(self):
        """URL with /sse?query should create SSETransport."""
        transport = infer_transport("https://example.com/sse?token=abc")
        assert isinstance(transport, SSETransport)

    def test_anyurl_http_creates_streamable_http_transport(self):
        """AnyUrl (HTTP) should create StreamableHttpTransport."""
        url = AnyUrl("https://example.com/mcp")
        transport = infer_transport(url)
        assert isinstance(transport, StreamableHttpTransport)

    def test_anyurl_sse_creates_sse_transport(self):
        """AnyUrl (SSE) should create SSETransport."""
        url = AnyUrl("https://example.com/sse")
        transport = infer_transport(url)
        assert isinstance(transport, SSETransport)


class TestInferTransportWithConfig:
    """Tests for infer_transport when passing MCPConfig or dict config."""

    def test_dict_config_creates_mcp_config_transport(self):
        """dict config should create MCPConfigTransport."""
        config = {
            "mcpServers": {
                "weather": {"url": "https://weather.example.com/mcp"},
            }
        }
        transport = infer_transport(config)
        assert isinstance(transport, MCPConfigTransport)

    def test_dict_config_multiple_servers(self):
        """dict config with multiple servers should create MCPConfigTransport."""
        config = {
            "mcpServers": {
                "weather": {"url": "https://weather.example.com/mcp"},
                "calendar": {"url": "https://calendar.example.com/mcp"},
            }
        }
        transport = infer_transport(config)
        assert isinstance(transport, MCPConfigTransport)

    def test_mcp_config_object_creates_mcp_config_transport(self):
        """MCPConfig object should create MCPConfigTransport."""
        config_dict = {
            "mcpServers": {
                "test": {"url": "https://example.com/mcp"},
            }
        }
        config = MCPConfig.model_validate(config_dict)
        transport = infer_transport(config)
        assert isinstance(transport, MCPConfigTransport)


class TestInferTransportInvalidInputs:
    """Tests for infer_transport with invalid inputs."""

    def test_unknown_type_raises(self):
        """Unknown type should raise ValueError."""
        with pytest.raises(ValueError, match="Could not infer a valid transport"):
            infer_transport(123)  # type: ignore[arg-type]  # ty:ignore[no-matching-overload]

    def test_none_raises(self):
        """None should raise ValueError."""
        with pytest.raises(ValueError, match="Could not infer a valid transport"):
            infer_transport(None)  # type: ignore[arg-type]  # ty:ignore[no-matching-overload]

    def test_empty_string_raises(self):
        """Empty string should raise ValueError.

        Note: Path("").exists() returns True on some systems (current directory),
        so it may enter the file path branch and raise "Unsupported script type".
        """
        with pytest.raises(ValueError):
            infer_transport("")

    def test_list_raises(self):
        """List should raise ValueError."""
        with pytest.raises(ValueError, match="Could not infer a valid transport"):
            infer_transport(["http://example.com"])  # type: ignore[arg-type]  # ty:ignore[no-matching-overload]


class TestInferTransportTypeCheckingOrder:
    """Tests for the type checking order in infer_transport."""

    def test_client_transport_takes_precedence_over_fastmcp(self):
        """ClientTransport should be returned even if it's also a FastMCP.

        This tests the order of isinstance checks - ClientTransport comes first.
        """
        mcp = FastMCP("test")
        transport = FastMCPTransport(mcp=mcp)
        result = infer_transport(transport)
        assert result is transport

    def test_non_http_non_existent_file_raises(self, tmp_path: Path):
        """Non-HTTP, non-existent file string should raise ValueError."""
        non_existent_path = str(tmp_path / "nonexistent.py")
        with pytest.raises(ValueError, match="Could not infer a valid transport"):
            infer_transport(non_existent_path)


class TestInferTransportSseUrlDetection:
    """Tests for SSE URL detection edge cases."""

    def test_sse_at_end_of_path(self):
        """URL ending with /sse should be SSE."""
        transport = infer_transport("https://example.com/mcp/sse")
        assert isinstance(transport, SSETransport)

    def test_sse_with_trailing_slash(self):
        """URL with /sse/ should be SSE."""
        transport = infer_transport("https://example.com/sse/")
        assert isinstance(transport, SSETransport)

    def test_sse_with_query_params(self):
        """URL with /sse?query should be SSE."""
        transport = infer_transport("https://example.com/sse?token=abc&foo=bar")
        assert isinstance(transport, SSETransport)

    def test_sse_with_fragment(self):
        """URL with /sse#fragment should be SSE."""
        transport = infer_transport("https://example.com/sse#section")
        assert isinstance(transport, SSETransport)

    def test_sse_in_path_but_not_at_end(self):
        """URL with /sse in middle of path should be SSE."""
        transport = infer_transport("https://example.com/sse/endpoint")
        assert isinstance(transport, SSETransport)

    def test_not_sse_when_ss_in_path(self):
        """URL with 'ss' but not 'sse' should not be SSE."""
        transport = infer_transport("https://example.com/ssendpoint")
        assert isinstance(transport, StreamableHttpTransport)

    def test_not_sse_when_sse_in_query(self):
        """URL with 'sse' only in query string should not be SSE."""
        transport = infer_transport("https://example.com/mcp?endpoint=sse")
        assert isinstance(transport, StreamableHttpTransport)


class TestInferTransportOverloadCoverage:
    """Tests specifically designed to cover all @overload signatures."""

    def test_overload_client_transport_t(self):
        """Cover: infer_transport(transport: ClientTransportT) -> ClientTransportT."""
        transport = StreamableHttpTransport("https://example.com/mcp")
        result = infer_transport(transport)
        assert result is transport
        assert type(result) is StreamableHttpTransport

    def test_overload_fastmcp(self):
        """Cover: infer_transport(transport: FastMCP) -> FastMCPTransport."""
        mcp = FastMCP("test")
        result = infer_transport(mcp)
        assert isinstance(result, FastMCPTransport)

    def test_overload_fastmcp1server(self):
        """Cover: infer_transport(transport: FastMCP1Server) -> FastMCPTransport."""
        mcp = FastMCP1Server("test-1x")
        result = infer_transport(mcp)
        assert isinstance(result, FastMCPTransport)

    def test_overload_mcpconfig(self):
        """Cover: infer_transport(transport: MCPConfig) -> MCPConfigTransport."""
        config_dict = {
            "mcpServers": {
                "test": {"url": "https://example.com/mcp"},
            }
        }
        config = MCPConfig.model_validate(config_dict)
        result = infer_transport(config)
        assert isinstance(result, MCPConfigTransport)

    def test_overload_dict(self):
        """Cover: infer_transport(transport: dict[str, Any]) -> MCPConfigTransport."""
        config: dict[str, Any] = {
            "mcpServers": {
                "test": {"url": "https://example.com/mcp"},
            }
        }
        result = infer_transport(config)
        assert isinstance(result, MCPConfigTransport)

    def test_overload_anyurl(self):
        """Cover: infer_transport(transport: AnyUrl) -> SSETransport | StreamableHttpTransport."""
        url = AnyUrl("https://example.com/mcp")
        result = infer_transport(url)
        assert isinstance(result, StreamableHttpTransport)

    def test_overload_anyurl_sse(self):
        """Cover: infer_transport(transport: AnyUrl) -> SSETransport."""
        url = AnyUrl("https://example.com/sse")
        result = infer_transport(url)
        assert isinstance(result, SSETransport)

    def test_overload_str_url(self):
        """Cover: infer_transport(transport: str) -> StreamableHttpTransport."""
        result = infer_transport("https://example.com/mcp")
        assert isinstance(result, StreamableHttpTransport)

    def test_overload_str_sse(self):
        """Cover: infer_transport(transport: str) -> SSETransport."""
        result = infer_transport("https://example.com/sse")
        assert isinstance(result, SSETransport)

    def test_overload_str_python_file(self, tmp_path: Path):
        """Cover: infer_transport(transport: str) -> PythonStdioTransport."""
        script_path = tmp_path / "server.py"
        script_path.write_text("print('hello')")
        result = infer_transport(str(script_path))
        assert isinstance(result, PythonStdioTransport)

    def test_overload_str_node_file(self, tmp_path: Path):
        """Cover: infer_transport(transport: str) -> NodeStdioTransport."""
        script_path = tmp_path / "server.js"
        script_path.write_text("console.log('hello')")
        result = infer_transport(str(script_path))
        assert isinstance(result, NodeStdioTransport)

    def test_overload_path_python_file(self, tmp_path: Path):
        """Cover: infer_transport(transport: Path) -> PythonStdioTransport."""
        script_path = tmp_path / "server.py"
        script_path.write_text("print('hello')")
        result = infer_transport(script_path)
        assert isinstance(result, PythonStdioTransport)

    def test_overload_path_node_file(self, tmp_path: Path):
        """Cover: infer_transport(transport: Path) -> NodeStdioTransport."""
        script_path = tmp_path / "server.js"
        script_path.write_text("console.log('hello')")
        result = infer_transport(script_path)
        assert isinstance(result, NodeStdioTransport)
