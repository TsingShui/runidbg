#![cfg(all(feature = "rpc", feature = "mcp"))]

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;

use runidbg_arm64_emu_tracer::script::mcp::McpServer;
use runidbg_arm64_emu_tracer::script::rpc::{start_rpc_server, RpcServerConfig, RpcSource};
use serde_json::{json, Value};

fn send_http(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, Value) {
    let mut stream = TcpStream::connect(addr).expect("connect rpc server");
    let body_bytes = body.unwrap_or("").as_bytes();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    );
    stream.write_all(req.as_bytes()).expect("write headers");
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).expect("write body");
    }
    stream.flush().expect("flush");

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read response");
    let text = String::from_utf8(raw).expect("utf8 response");
    let (head, body_str) = text.split_once("\r\n\r\n").expect("split http response");
    let status_line = head.lines().next().expect("status line");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .expect("status code")
        .parse()
        .expect("parse status code");
    let parsed: Value = serde_json::from_str(body_str)
        .unwrap_or_else(|e| panic!("invalid JSON body ({e}): {body_str}"));
    (status, parsed)
}

#[test]
fn test_rpc_server_http_and_jsonrpc() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let script = r#"
const emu = Emu.create();
const mod = emu.load("samples/libstatic-webp.so");

rpc.exports = {
    version() {
        return mod.call("WebPGetDecoderVersion");
    },
    echo(a, b) {
        return { a, b, sum: a + b };
    },
};
"#;

    let handle = start_rpc_server(
        RpcSource::Inline {
            code: script.to_string(),
            base_dir: root,
        },
        RpcServerConfig {
            listen_addr: "127.0.0.1:0".to_string(),
            allow_eval: true,
            ..Default::default()
        },
    )
    .expect("start_rpc_server");

    let addr = handle.local_addr();
    assert_eq!(handle.workers(), 1);

    // 1. GET /health
    let (status, health) = send_http(addr, "GET", "/health", None);
    assert_eq!(status, 200);
    assert_eq!(health["status"], "ok");
    assert_eq!(health["workers"], 1);
    assert!(health["exports"].is_array());

    // 2. GET /exports
    let (status, exports) = send_http(addr, "GET", "/exports", None);
    assert_eq!(status, 200);
    let list = exports["exports"].as_array().expect("exports array");
    assert!(list.iter().any(|v| v == "version"));
    assert!(list.iter().any(|v| v == "echo"));

    // 3. POST /call/version
    let (status, ver_resp) = send_http(addr, "POST", "/call/version", Some("[]"));
    assert_eq!(status, 200);
    let ver = ver_resp["result"].as_u64().expect("version u64");
    assert!(ver > 0, "WebPGetDecoderVersion should be > 0, got {ver}");

    // 4. POST /rpc (JSON-RPC 2.0 rpc.list)
    let rpc_list_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "rpc.list"
    })
    .to_string();
    let (status, rpc_list_resp) = send_http(addr, "POST", "/rpc", Some(&rpc_list_req));
    assert_eq!(status, 200);
    assert_eq!(rpc_list_resp["id"], 1);
    assert!(rpc_list_resp["result"]
        .as_array()
        .expect("rpc.list result")
        .iter()
        .any(|v| v == "echo"));

    // 5. POST /rpc (JSON-RPC 2.0 echo)
    let rpc_echo_req = json!({
        "jsonrpc": "2.0",
        "id": "req-2",
        "method": "echo",
        "params": [17, 25]
    })
    .to_string();
    let (status, rpc_echo_resp) = send_http(addr, "POST", "/rpc", Some(&rpc_echo_req));
    assert_eq!(status, 200);
    assert_eq!(rpc_echo_resp["id"], "req-2");
    assert_eq!(rpc_echo_resp["result"]["sum"], 42);

    // 6. POST /eval
    let eval_req = json!({
        "code": "console.log('rpc-eval-log'); 6 * 7"
    })
    .to_string();
    let (status, eval_resp) = send_http(addr, "POST", "/eval", Some(&eval_req));
    assert_eq!(status, 200);
    assert_eq!(eval_resp["result"], 42);
    assert_eq!(eval_resp["logs"], json!(["[log] rpc-eval-log"]));

    // 7. Unknown RPC method returns error
    let (status, err_resp) = send_http(addr, "POST", "/call/not_found", Some("[]"));
    assert_eq!(status, 500);
    assert!(err_resp["error"].is_string());

    handle.shutdown();
}

#[test]
fn test_rpc_multi_worker_batch_and_async_exports() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let script = r#"
const emu = Emu.create();
const mod = emu.load("samples/libstatic-webp.so");
const snap = emu.snapshot();

rpc.exports = {
    async asyncVersion(tag) {
        emu.restore(snap);
        const v = await Promise.resolve(mod.call("WebPGetDecoderVersion"));
        return { tag, version: v };
    },
    mul(a, b) {
        return a * b;
    },
};
"#;

    let handle = start_rpc_server(
        RpcSource::Inline {
            code: script.to_string(),
            base_dir: root,
        },
        RpcServerConfig {
            listen_addr: "127.0.0.1:0".to_string(),
            workers: 4,
            max_queue: 256,
            timeout_ms: 10_000,
            ..Default::default()
        },
    )
    .expect("start multi-worker rpc server");

    let addr = handle.local_addr();
    assert_eq!(handle.workers(), 4);

    // 1. /health reports 4 workers
    let (status, health) = send_http(addr, "GET", "/health", None);
    assert_eq!(status, 200);
    assert_eq!(health["workers"], 4);

    // 2. async rpc.exports method works
    let (status, async_resp) = send_http(addr, "POST", "/call/asyncVersion", Some(r#"["t0"]"#));
    assert_eq!(status, 200);
    assert_eq!(async_resp["result"]["tag"], "t0");
    assert!(async_resp["result"]["version"].as_u64().unwrap() > 0);

    // 3. JSON-RPC 2.0 Batch fans out across worker pool and preserves response order
    let batch: Vec<Value> = (0..12)
        .map(|i| {
            json!({
                "jsonrpc": "2.0",
                "id": i,
                "method": "mul",
                "params": [i, 3]
            })
        })
        .collect();
    let batch_body = serde_json::to_string(&batch).unwrap();
    let (status, batch_resp) = send_http(addr, "POST", "/rpc", Some(&batch_body));
    assert_eq!(status, 200);
    let arr = batch_resp.as_array().expect("batch response array");
    assert_eq!(arr.len(), 12);
    for (i, item) in arr.iter().enumerate() {
        assert_eq!(item["id"], i);
        assert_eq!(item["result"], i * 3);
    }

    // 4. Concurrent multi-client stress test (8 threads x 2 requests = 16 parallel calls)
    let mut threads = Vec::new();
    for t in 0..8usize {
        threads.push(std::thread::spawn(move || {
            for k in 0..2usize {
                let tag = format!("t{t}-k{k}");
                let body = serde_json::to_string(&json!([tag])).unwrap();
                let (st, resp) = send_http(addr, "POST", "/call/asyncVersion", Some(&body));
                assert_eq!(st, 200);
                assert_eq!(resp["result"]["tag"], tag);
                assert!(resp["result"]["version"].as_u64().unwrap() > 0);
            }
        }));
    }
    for th in threads {
        th.join().expect("client thread panic");
    }

    handle.shutdown();
}

fn send_http_raw(addr: SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).expect("connect rpc server");
    let body_bytes = body.unwrap_or("").as_bytes();
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body_bytes.len()
    );
    stream.write_all(req.as_bytes()).expect("write headers");
    if !body_bytes.is_empty() {
        stream.write_all(body_bytes).expect("write body");
    }
    stream.flush().expect("flush");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("read response");
    let text = String::from_utf8(raw).expect("utf8 response");
    let (head, body_str) = text.split_once("\r\n\r\n").expect("split http response");
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, body_str.to_string())
}

#[test]
fn test_rpc_phase1_hard_timeout_metrics_and_reload() {
    let tmp_dir = std::env::temp_dir().join(format!("runidbg_p1_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let script_path = tmp_dir.join("service.js");

    let root_str = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("samples/libstatic-webp.so")
        .to_string_lossy()
        .into_owned();
    // v1 script: exposes version() and infiniteLoop() (ARM64 `b #0` = 0x14000000 in executable .text)
    let v1_js = format!(
        r#"
const emu = Emu.create();
const mod = emu.load({root_str:?});
const fnAddr = mod.symbol("WebPGetDecoderVersion");
emu.mem.patch(fnAddr, new Uint8Array([0x00, 0x00, 0x00, 0x14]));
const snap = emu.snapshot();

rpc.exports = {{
    version() {{ return "v1"; }},
    infiniteLoop() {{
        emu.restore(snap);
        return emu.call(fnAddr);
    }},
}};
"#
    );
    std::fs::write(&script_path, v1_js).expect("write v1 script");

    let handle = start_rpc_server(
        RpcSource::File(script_path.clone()),
        RpcServerConfig {
            listen_addr: "127.0.0.1:0".to_string(),
            workers: 2,
            timeout_ms: 5_000,
            max_instructions: 64,
            allow_reload: true,
            ..Default::default()
        },
    )
    .expect("start phase1 rpc server");

    let addr = handle.local_addr();

    // 1. Normal call returns v1
    let (st, resp) = send_http(addr, "POST", "/call/version", Some("[]"));
    assert_eq!(st, 200);
    assert_eq!(resp["result"], "v1");

    // 2. Infinite loop is hard-killed by Unicorn max_instructions -> HTTP 504
    let (st, timeout_resp) = send_http(addr, "POST", "/call/infiniteLoop", Some("[]"));
    assert_eq!(
        st, 504,
        "expected 504 on instruction budget exceeded: {timeout_resp}"
    );

    // 3. Worker immediately recovers and serves subsequent requests
    let (st, resp2) = send_http(addr, "POST", "/call/version", Some("[]"));
    assert_eq!(st, 200);
    assert_eq!(resp2["result"], "v1");

    // 4. GET /metrics (JSON + Prometheus)
    let (st, metrics_json) = send_http(addr, "GET", "/metrics", None);
    assert_eq!(st, 200);
    assert_eq!(metrics_json["workers"], 2);
    assert!(metrics_json["requests_ok"].as_u64().unwrap() >= 2);
    assert!(metrics_json["requests_timeout"].as_u64().unwrap() >= 1);

    let (st, prom_text) = send_http_raw(addr, "GET", "/metrics?format=prom", None);
    assert_eq!(st, 200);
    assert!(prom_text.contains("runidbg_rpc_workers 2"));
    assert!(prom_text.contains("runidbg_rpc_requests_total{status=\"timeout\"} 1"));

    // 5. Hot reload to v2
    let v2_js = r#"
rpc.exports = {
    version() { return "v2"; },
};
"#;
    std::fs::write(&script_path, v2_js).expect("write v2 script");
    let (st, reload_resp) = send_http(addr, "POST", "/admin/reload", None);
    assert_eq!(st, 200);
    assert_eq!(reload_resp["ok"], true);
    assert_eq!(reload_resp["reload_epoch"], 1);

    let (st, v2_resp) = send_http(addr, "POST", "/call/version", Some("[]"));
    assert_eq!(st, 200);
    assert_eq!(v2_resp["result"], "v2");

    // 6. Broken v3 script is rejected on reload without breaking live v2 workers
    std::fs::write(&script_path, "this is broken syntax {{{").expect("write broken v3");
    let (st, bad_reload) = send_http(addr, "POST", "/admin/reload", None);
    assert_eq!(st, 500);
    assert_eq!(bad_reload["ok"], false);

    let (st, still_v2) = send_http(addr, "POST", "/call/version", Some("[]"));
    assert_eq!(st, 200);
    assert_eq!(still_v2["result"], "v2");

    handle.shutdown();
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

fn mcp_call_raw(server: &mut McpServer, id: u64, name: &str, arguments: Value) -> (bool, String) {
    let req = json!({
        "jsonrpc": "2.0",
        "id": id,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": arguments
        }
    })
    .to_string();
    let raw = server
        .handle_message(&req)
        .expect("tools/call must return a response");
    let resp: Value = serde_json::from_str(&raw).expect("valid json response");
    assert_eq!(resp["id"], id);
    assert!(
        resp.get("error").is_none(),
        "unexpected JSON-RPC error: {resp}"
    );
    let result = &resp["result"];
    let is_error = result["isError"].as_bool().expect("result.isError bool");
    let text = result["content"][0]["text"]
        .as_str()
        .expect("content[0].text")
        .to_string();
    (is_error, text)
}

fn mcp_search(server: &mut McpServer, id: u64, arguments: Value) -> String {
    let (is_err, text) = mcp_call_raw(server, id, "search_api", arguments);
    assert!(!is_err, "search_api failed unexpectedly: {text}");
    text
}

fn mcp_exec(server: &mut McpServer, id: u64, arguments: Value) -> Value {
    let (is_err, text) = mcp_call_raw(server, id, "execute", arguments);
    assert!(!is_err, "execute failed unexpectedly: {text}");
    let env: Value = serde_json::from_str(&text).expect("execute json envelope");
    assert_eq!(env["ok"], true, "expected ok=true envelope: {env}");
    env
}

fn mcp_exec_err(server: &mut McpServer, id: u64, arguments: Value) -> Value {
    let (is_err, text) = mcp_call_raw(server, id, "execute", arguments);
    assert!(is_err, "expected execute error, got success: {text}");
    let env: Value = serde_json::from_str(&text).expect("execute error json envelope");
    assert_eq!(env["ok"], false, "expected ok=false envelope: {env}");
    env
}

#[test]
fn test_mcp_server_protocol_and_tools() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut server = McpServer::new(&root, None).expect("McpServer::new");

    // 1. initialize
    let init_raw = server
        .handle_message(
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": { "protocolVersion": "2024-11-05" }
            })
            .to_string(),
        )
        .expect("initialize response");
    let init: Value = serde_json::from_str(&init_raw).unwrap();
    assert_eq!(init["result"]["serverInfo"]["name"], "runidbg");
    assert!(init["result"]["capabilities"]["tools"].is_object());

    // 2. notifications/initialized -> None
    let notif = server.handle_message(
        &json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        })
        .to_string(),
    );
    assert!(notif.is_none());

    // 3. ping
    let ping_raw = server
        .handle_message(&json!({ "jsonrpc": "2.0", "id": 2, "method": "ping" }).to_string())
        .expect("ping response");
    let ping: Value = serde_json::from_str(&ping_raw).unwrap();
    assert_eq!(ping["result"], json!({}));

    // 4. tools/list: ONLY 2 tools (`search_api`, `execute`) with ultra-compact schema (<2.5 KB)
    let list_raw = server
        .handle_message(&json!({ "jsonrpc": "2.0", "id": 3, "method": "tools/list" }).to_string())
        .expect("tools/list response");
    let list: Value = serde_json::from_str(&list_raw).unwrap();
    let tools = list["result"]["tools"].as_array().expect("tools array");
    assert_eq!(tools.len(), 2, "Code Mode must expose exactly 2 tools");
    assert_eq!(tools[0]["name"], "search_api");
    assert_eq!(tools[1]["name"], "execute");
    let schema_bytes = list["result"]["tools"].to_string().len();
    assert!(
        schema_bytes < 2500,
        "tools/list schema must stay compact (<2.5 KB), got {schema_bytes} bytes"
    );

    // Unknown/legacy tool names must fail cleanly with structured JSON
    let (unknown_err, unknown_txt) = mcp_call_raw(&mut server, 4, "emu_create", json!({}));
    assert!(unknown_err);
    let unknown_v: Value = serde_json::from_str(&unknown_txt).unwrap();
    assert_eq!(unknown_v["ok"], false);

    // 5. search_api: overview (default & explicit), recipes, all module topics, and multi-token/dotted queries
    let default_doc = mcp_search(&mut server, 10, json!({}));
    let overview_doc = mcp_search(&mut server, 11, json!({ "topic": "overview" }));
    assert_eq!(default_doc, overview_doc);
    for kw in [
        "Emu",
        "Trace",
        "fs",
        "require",
        "hex",
        "`S`",
        "`$last`",
        "`cwd`",
        "reg64",
        "freezeLayout",
        "withLocalFrame",
        "level: \"full\"",
        "traceSlice",
        "listThreads",
        "runThreads",
    ] {
        assert!(
            overview_doc.contains(kw),
            "overview doc missing `{kw}`:\n{overview_doc}"
        );
    }

    let recipes_doc = mcp_search(&mut server, 12, json!({ "topic": "recipes" }));
    assert!(recipes_doc.contains("EnvDiag"));
    assert!(recipes_doc.contains("decompileSlice"));
    assert!(recipes_doc.contains("Trace.diffTaint"));
    assert!(recipes_doc.contains("Emu.loadTape"));

    for (idx, topic) in [
        "emu",
        "jni",
        "hook",
        "mem",
        "vfs",
        "net",
        "diag",
        "dex",
        "trace",
        "decompile",
        "vm",
        "tape",
        "timetravel",
        "asm",
    ]
    .iter()
    .enumerate()
    {
        let doc = mcp_search(&mut server, 20 + idx as u64, json!({ "topic": topic }));
        assert!(
            doc.len() > 150,
            "topic `{topic}` unexpectedly short:\n{doc}"
        );
    }
    let asm_doc = mcp_search(&mut server, 40, json!({ "topic": "asm" }));
    assert!(asm_doc.contains("disasm("), "asm topic missing disasm");
    assert!(
        asm_doc.contains("DisasmInstruction"),
        "asm topic missing DisasmInstruction"
    );
    let trace_doc = mcp_search(&mut server, 41, json!({ "topic": "trace" }));
    for sym in [
        "dump(",
        "searchVal(",
        "searchAscii(",
        "searchBytes(",
        "calltree(",
        "cryptoScan(",
        "listThreads(",
        "packThreadDir(",
        "simdDeltas(",
        "nzcvDelta(",
        "ThreadTraceSummary",
    ] {
        assert!(trace_doc.contains(sym), "trace topic missing `{sym}`");
    }
    let tt_doc = mcp_search(&mut server, 411, json!({ "topic": "timetravel" }));
    assert!(
        tt_doc.contains("traceSlice("),
        "timetravel topic missing traceSlice"
    );
    assert!(
        tt_doc.contains("TimeTravelTraceSliceOptions"),
        "timetravel topic missing slice options"
    );

    // Multi-token AND & dotted queries + limit
    let q_disasm = mcp_search(
        &mut server,
        42,
        json!({ "query": "disasm mem", "limit": 5 }),
    );
    assert!(q_disasm.contains("disasm("), "{q_disasm}");
    let q_crypto = mcp_search(&mut server, 43, json!({ "query": "trace cryptoscan" }));
    assert!(q_crypto.contains("cryptoScan("), "{q_crypto}");
    let q_calltree = mcp_search(&mut server, 44, json!({ "query": "trace calltree" }));
    assert!(q_calltree.contains("calltree("), "{q_calltree}");
    let q_bytes = mcp_search(&mut server, 45, json!({ "query": "trace searchbytes" }));
    assert!(q_bytes.contains("searchBytes("), "{q_bytes}");
    let q_rodata = mcp_search(&mut server, 46, json!({ "query": "decompile rodata" }));
    assert!(q_rodata.contains("foldRodata"), "{q_rodata}");
    let q_dot_emu = mcp_search(&mut server, 461, json!({ "query": "Emu.disasm" }));
    assert!(
        q_dot_emu.contains("## Emu") && q_dot_emu.contains("disasm("),
        "{q_dot_emu}"
    );
    let q_dot_trace = mcp_search(&mut server, 462, json!({ "query": "Trace.diff" }));
    assert!(
        q_dot_trace.contains("## Trace") && q_dot_trace.contains("diff("),
        "{q_dot_trace}"
    );
    let q_dot_mem = mcp_search(&mut server, 463, json!({ "query": "emu.mem.disasm" }));
    assert!(
        q_dot_mem.contains("MemNamespace") && q_dot_mem.contains("disasm("),
        "{q_dot_mem}"
    );
    let q_dot_jni = mcp_search(&mut server, 464, json!({ "query": "jni.hookField" }));
    assert!(
        q_dot_jni.contains("JniNamespace") && q_dot_jni.contains("hookField("),
        "{q_dot_jni}"
    );
    let q_dot_tt = mcp_search(&mut server, 465, json!({ "query": "tt.traceSlice" }));
    assert!(
        q_dot_tt.contains("TimeTravelHandle") && q_dot_tt.contains("traceSlice("),
        "{q_dot_tt}"
    );
    let q_dot_threads = mcp_search(&mut server, 466, json!({ "query": "Trace.listThreads" }));
    assert!(
        q_dot_threads.contains("## Trace") && q_dot_threads.contains("listThreads("),
        "{q_dot_threads}"
    );
    let (bad_topic_err, bad_topic_txt) = mcp_call_raw(
        &mut server,
        47,
        "search_api",
        json!({ "topic": "no_such_topic" }),
    );
    assert!(bad_topic_err);
    assert_eq!(
        serde_json::from_str::<Value>(&bad_topic_txt).unwrap()["ok"],
        false
    );

    // 6. execute ergonomics: expr w/ trailing `;`, object literal, block `return`, async/await, S, circular JSON, BigInt/Bytes/Error
    let e_expr = mcp_exec(&mut server, 100, json!({ "code": "40 + 2;" }));
    assert_eq!(e_expr["result"], 42);

    let e_obj = mcp_exec(
        &mut server,
        101,
        json!({ "code": "{ answer: $last, hasCwd: cwd.length > 0 };" }),
    );
    assert_eq!(e_obj["result"]["answer"], 42);
    assert_eq!(e_obj["result"]["hasCwd"], true);

    let e_block = mcp_exec(
        &mut server,
        102,
        json!({
            "code": r#"
                console.log("hello-code-mode");
                S.counter = 10;
                const v = await Promise.resolve(S.counter * 3);
                return { v, big: 18446744073709551615n, raw: new Uint8Array([0x7f, 0x45, 0x4c, 0x46]) };
            "#
        }),
    );
    assert_eq!(e_block["result"]["v"], 30);
    assert_eq!(e_block["result"]["big"], "18446744073709551615");
    assert_eq!(e_block["result"]["raw"]["__type"], "bytes");
    assert_eq!(e_block["result"]["raw"]["hex"], "7f454c46");
    assert_eq!(e_block["result"]["raw"]["length"], 4);
    assert_eq!(e_block["logs"], json!(["[log] hello-code-mode"]));

    let e_async_expr = mcp_exec(
        &mut server,
        103,
        json!({ "code": "await Promise.resolve(S.counter + 5);" }),
    );
    assert_eq!(e_async_expr["result"], 15);

    let e_circ = mcp_exec(
        &mut server,
        104,
        json!({
            "code": r#"
                const shared = { tag: "ok" };
                const a = { id: 1, err: new RangeError("oob"), dag: [shared, shared] };
                a.self = a;
                return a;
            "#
        }),
    );
    assert_eq!(e_circ["result"]["self"], "[Circular]");
    assert_eq!(
        e_circ["result"]["dag"],
        json!([{ "tag": "ok" }, { "tag": "ok" }])
    );
    assert_eq!(e_circ["result"]["err"]["__type"], "error");
    assert_eq!(e_circ["result"]["err"]["name"], "RangeError");
    assert_eq!(e_circ["result"]["err"]["message"], "oob");

    // 7. $last + UTF-8-safe truncation & summary
    let e_trunc = mcp_exec(
        &mut server,
        105,
        json!({
            "code": "Array.from({ length: 150 }, (_, i) => ({ i, label: '中文测试🚀_' + i }))",
            "maxOutputChars": 500
        }),
    );
    assert_eq!(e_trunc["truncated"], true);
    assert!(e_trunc["fullChars"].as_u64().unwrap() > 500);
    assert_eq!(e_trunc["preview"].as_str().unwrap().chars().count(), 500);
    assert_eq!(e_trunc["lastSummary"]["type"], "array");
    assert_eq!(e_trunc["lastSummary"]["length"], 150);
    assert!(e_trunc["hint"].as_str().unwrap().contains("$last"));

    let e_slice = mcp_exec(
        &mut server,
        106,
        json!({ "code": "$last.slice(-2).map(x => x.i)" }),
    );
    assert_eq!(e_slice["result"], json!([148, 149]));

    // 8. reset: true (without code and with code)
    let e_reset_only = mcp_exec(&mut server, 107, json!({ "reset": true }));
    assert_eq!(e_reset_only["reset"], true);
    assert_eq!(e_reset_only["result"], Value::Null);
    let e_after_reset = mcp_exec(
        &mut server,
        108,
        json!({ "code": "({ counter: S.counter ?? null, last: $last ?? null })" }),
    );
    assert_eq!(
        e_after_reset["result"],
        json!({ "counter": null, "last": null })
    );

    let e_reset_with_code = mcp_exec(
        &mut server,
        109,
        json!({ "reset": true, "code": "S.fresh = 777; return S.fresh;" }),
    );
    assert_eq!(e_reset_with_code["reset"], true);
    assert_eq!(e_reset_with_code["result"], 777);

    // 9. Emulator workflow + nanosecond clock + hook + diag + NEW Emu.disasm & emu.mem.disasm
    let e_emu = mcp_exec(
        &mut server,
        110,
        json!({
            "code": r#"
                S.emu = Emu.create({ timeNs: "1735000000123456789", clockStepNs: 0, freezeLayout: true });
                const t0 = S.emu.vfs.timeInfo();
                S.emu.vfs.advanceTimeNs(211n);
                const t1 = S.emu.vfs.timeInfo();
                S.mod = S.emu.load(cwd + "/samples/libstatic-webp.so");
                const fnAddr = S.mod.symbol("WebPGetDecoderVersion");
                const ver = S.mod.call("WebPGetDecoderVersion");
                const magic = hex(S.emu.mem.readBytes(S.mod.base, 4));
                const scanHits = S.emu.mem.scan(S.mod.base, 64, "7f 45 4c 46");
                const regs = S.emu.regs.dump();

                // Hook capture
                let hookHits = 0;
                const h = S.emu.hook.attach(fnAddr, { onEnter() { hookHits++; } });
                const ver2 = S.mod.call("WebPGetDecoderVersion");
                h.detach();

                // EnvDiag
                S.emu.diag.enable();
                const patchJs = S.emu.diag.generatePatchJs();

                // New JS API #1: Emu.disasm + emu.mem.disasm
                const memDis = S.emu.mem.disasm(fnAddr, 4);
                const rawBytes = S.emu.mem.readBytes(fnAddr, 8);
                const staticDis = Emu.disasm(rawBytes, fnAddr);

                S.fnAddr = fnAddr;
                return {
                    t0Ns: t0.unixNs,
                    t1Ns: t1.unixNs,
                    ver,
                    ver2,
                    magic,
                    scanCount: scanHits.length,
                    hasPc: regs.pc !== undefined,
                    hookHits,
                    hasPatchJs: typeof patchJs === "string",
                    memDisLen: memDis.length,
                    memDis0Asm: memDis[0].asm,
                    staticDisLen: staticDis.length,
                    staticDis0AddrHex: staticDis[0].addrHex
                };
            "#
        }),
    );
    assert_eq!(e_emu["result"]["t0Ns"], "1735000000123456789");
    assert_eq!(e_emu["result"]["t1Ns"], "1735000000123457000");
    assert!(e_emu["result"]["ver"].as_u64().unwrap() > 0);
    assert_eq!(e_emu["result"]["ver"], e_emu["result"]["ver2"]);
    assert_eq!(e_emu["result"]["magic"], "7f454c46");
    assert!(e_emu["result"]["scanCount"].as_u64().unwrap() >= 1);
    assert_eq!(e_emu["result"]["hasPc"], true);
    assert_eq!(e_emu["result"]["hookHits"], 1);
    assert_eq!(e_emu["result"]["hasPatchJs"], true);
    assert_eq!(e_emu["result"]["memDisLen"], 4);
    assert!(e_emu["result"]["memDis0Asm"].is_string());
    assert_eq!(e_emu["result"]["staticDisLen"], 2);
    assert!(e_emu["result"]["staticDis0AddrHex"]
        .as_str()
        .unwrap()
        .starts_with("0x"));

    // 10. Full Trace + ALL 3 remaining NEW JS Trace APIs (dump/searchVal/searchAscii/searchBytes, calltree, cryptoScan)
    let tmp_idx =
        std::env::temp_dir().join(format!("runidbg_mcp_cm_trace_{}.idx", std::process::id()));
    let tmp_idx_lit = serde_json::to_string(&tmp_idx.to_string_lossy()).unwrap();
    let e_trace = mcp_exec(
        &mut server,
        111,
        json!({
            "code": format!(r#"
                const e = Emu.create({{ freezeLayout: true }});
                const m = e.load(cwd + "/samples/libstatic-webp.so");
                const entry = m.symbol("WebPGetDecoderVersion");
                const buf = e.mem.allocScratch(64);
                const code = Emu.asm(`
                    mov w1, #0x4f43
                    movk w1, #0x4544, lsl #16
                    str w1, [x0]
                    mov w2, #0xbeef
                    movk w2, #0xdead, lsl #16
                    str w2, [x0, #4]
                    mov w3, #0x2301
                    movk w3, #0x6745, lsl #16
                    stp x29, x30, [sp, #-16]!
                    bl helper
                    ldp x29, x30, [sp], #16
                    mov x0, x3
                    ret
                helper:
                    add w3, w3, #1
                    ret
                `, entry);
                e.mem.patch(entry, code);
                e.trace.start({{ output: {tmp_idx_lit}, level: "full", start: entry, end: entry + 0x100, capacity: 4096 }});
                const ret = e.call(entry, buf);
                const stats = e.trace.stop();

                const tr = Trace.open({tmp_idx_lit});
                const dumped = tr.dump({{ base: m.base, showOpcode: true, limit: 10 }});
                const byVal = tr.searchVal(0x67452301, {{ base: m.base, limit: 10 }});
                const byAscii = tr.searchAscii("CODE", {{ base: m.base, limit: 10 }});
                const byBytes = tr.searchBytes("ef be ad de", {{ base: m.base, limit: 10 }});
                const tree = tr.calltree({{ base: m.base, maxDepth: 4, minInsns: 1 }});
                const crypto = tr.cryptoScan({{ base: m.base }});
                tr.close();
                return {{
                    ret,
                    records: stats.records,
                    extRecords: stats.extRecords,
                    dumpReturned: dumped.returned,
                    dumpLine0: dumped.lines[0],
                    valReturned: byVal.returned,
                    asciiHits: byAscii.hits.length,
                    asciiAddr: byAscii.hits[0]?.addr,
                    bytesHits: byBytes.hits.length,
                    treeReturned: tree.returned,
                    treeTotalNodes: tree.totalNodes,
                    cryptoTotalRecords: crypto.totalRecords,
                    cryptoIsArray: Array.isArray(crypto.groups),
                    buf
                }};
            "#)
        }),
    );
    assert_eq!(e_trace["result"]["ret"], 0x67452302u64);
    assert!(e_trace["result"]["records"].as_u64().unwrap() >= 10);
    assert!(e_trace["result"]["extRecords"].as_u64().unwrap() >= 2);
    assert!(e_trace["result"]["dumpReturned"].as_u64().unwrap() >= 1);
    let dump_line0 = e_trace["result"]["dumpLine0"].as_str().unwrap();
    assert!(
        dump_line0.contains("+0x"),
        "expected module/base relative offset in dump line 0: {dump_line0}"
    );
    assert!(e_trace["result"]["valReturned"].as_u64().unwrap() >= 1);
    assert_eq!(e_trace["result"]["asciiHits"], 1);
    assert_eq!(e_trace["result"]["asciiAddr"], e_trace["result"]["buf"]);
    assert_eq!(e_trace["result"]["bytesHits"], 1);
    assert!(e_trace["result"]["treeReturned"].as_u64().unwrap() >= 2);
    assert!(e_trace["result"]["treeTotalNodes"].as_u64().unwrap() >= 2);
    assert!(e_trace["result"]["cryptoTotalRecords"].as_u64().unwrap() >= 10);
    assert_eq!(e_trace["result"]["cryptoIsArray"], true);
    let _ = std::fs::remove_file(&tmp_idx);
    let _ = std::fs::remove_file(tmp_idx.with_extension("ext"));
    let _ = std::fs::remove_file(tmp_idx.with_extension("modules"));

    // 11. Tape save/checkpoint/inspect/load/seek & Time-Travel via `execute`
    let tmp_tape =
        std::env::temp_dir().join(format!("runidbg_mcp_cm_tape_{}.rtape", std::process::id()));
    let tmp_tt =
        std::env::temp_dir().join(format!("runidbg_mcp_cm_tt_{}.rtape", std::process::id()));
    let tmp_tape_lit = serde_json::to_string(&tmp_tape.to_string_lossy()).unwrap();
    let tmp_tt_lit = serde_json::to_string(&tmp_tt.to_string_lossy()).unwrap();
    let e_tape_tt = mcp_exec(
        &mut server,
        112,
        json!({
            "code": format!(r#"
                const sum1 = S.emu.saveTape({tmp_tape_lit}, "base");
                const cp1 = S.emu.checkpointTape({tmp_tape_lit}, "cp1");
                const info = Emu.inspectTape({tmp_tape_lit});
                const loaded = Emu.loadTape({tmp_tape_lit}, {{ checkpoint: 0 }});
                const sought = loaded.seekTape({tmp_tape_lit}, "cp1");

                S.emu.record.start({{ keyframeInterval: 100000 }});
                S.emu.call(S.fnAddr);
                S.emu.record.bookmark("end_mark");
                const ttSum = S.emu.record.stop({tmp_tt_lit});
                const tt = Emu.openTimeTravel({tmp_tt_lit});
                const atEnd = tt.seekBookmark("end_mark");
                const back = tt.stepBack(1);
                const rwMiss = tt.findPrevWrite(S.fnAddr, 4);
                const bytes = tt.mem.readBytes(S.fnAddr, 8);
                const closed = tt.close();
                return {{
                    tapeCpCount: info.checkpoints.length,
                    cp1Delta: cp1.isDelta,
                    sum1Label: sum1.checkpoints[0].label,
                    soughtLabel: sought.label,
                    ttTotal: tt.totalInsns,
                    atEndInsn: atEnd.insn,
                    backInsn: back.insn,
                    rwMiss,
                    bytesLen: bytes.length,
                    closed,
                    ttEndInsn: ttSum.timeline.endInsn
                }};
            "#)
        }),
    );
    assert_eq!(e_tape_tt["result"]["tapeCpCount"], 2);
    assert_eq!(e_tape_tt["result"]["cp1Delta"], true);
    assert_eq!(e_tape_tt["result"]["sum1Label"], "base");
    assert_eq!(e_tape_tt["result"]["soughtLabel"], "cp1");
    let tt_total = e_tape_tt["result"]["ttTotal"].as_u64().unwrap();
    assert!(tt_total >= 1);
    assert_eq!(e_tape_tt["result"]["atEndInsn"], tt_total);
    assert_eq!(e_tape_tt["result"]["backInsn"], tt_total - 1);
    assert_eq!(e_tape_tt["result"]["rwMiss"], Value::Null);
    assert_eq!(e_tape_tt["result"]["bytesLen"], 8);
    assert_eq!(e_tape_tt["result"]["closed"], true);
    let _ = std::fs::remove_file(&tmp_tape);
    let _ = std::fs::remove_file(&tmp_tt);

    // 12. timeoutMs enforcement on infinite loop (including freshly created emu)
    let e_timeout = mcp_exec_err(
        &mut server,
        113,
        json!({
            "code": r#"
                const e = Emu.create();
                const m = e.load(cwd + "/samples/libstatic-webp.so");
                const fnAddr = m.symbol("WebPGetDecoderVersion");
                e.mem.patch(fnAddr, Emu.asm("b #0", fnAddr));
                e.call(fnAddr);
            "#,
            "timeoutMs": 60
        }),
    );
    let timeout_err = e_timeout["error"].as_str().unwrap_or("");
    assert!(
        timeout_err.contains("超时") || timeout_err.to_ascii_lowercase().contains("timeout"),
        "expected timeout error, got: {e_timeout}"
    );

    // 13. Auto lastCrash attachment on uncaught guest crash (even on local non-S emu)
    let e_crash = mcp_exec_err(
        &mut server,
        114,
        json!({
            "code": r#"
                console.log("triggering-crash");
                const e = Emu.create();
                const m = e.load(cwd + "/samples/libstatic-webp.so");
                const fnAddr = m.symbol("WebPGetDecoderVersion");
                e.mem.patch(fnAddr, new Uint8Array([0xa9, 0xd5, 0x9b, 0xd2, 0x20, 0x01, 0x40, 0xf9, 0xc0, 0x03, 0x5f, 0xd6]));
                e.call(fnAddr);
            "#
        }),
    );
    assert_eq!(e_crash["logs"], json!(["[log] triggering-crash"]));
    let crash_txt = e_crash["crash"]
        .as_str()
        .expect("auto-attached crash field");
    assert!(
        crash_txt.contains("runidbg Guest Crash Report"),
        "{crash_txt}"
    );
    assert!(crash_txt.contains("READ_UNMAPPED"), "{crash_txt}");

    // Regression: subsequent unrelated JS errors (Error / TypeError / fs error) must NOT attach stale crash report
    for (req_id, bad_code) in [
        (1141, "throw new Error('unrelated error');"),
        (1142, "const x = null; x.foo;"),
        (
            1143,
            "fs.readText('/definitely_nonexistent_runidbg_path_12345');",
        ),
    ] {
        let e_unrelated = mcp_exec_err(&mut server, req_id, json!({ "code": bad_code }));
        assert!(
            e_unrelated.get("crash").is_none(),
            "unrelated error `{bad_code}` must not attach stale crash: {e_unrelated}"
        );
    }

    // 14. Streamable HTTP MCP (`/mcp`) with Code Mode tools
    let http_mcp =
        runidbg_arm64_emu_tracer::script::mcp::start_mcp_http_server("127.0.0.1:0", &root, None)
            .expect("start_mcp_http_server");
    let mcp_addr = http_mcp.local_addr();

    let ping_req = json!({ "jsonrpc": "2.0", "id": 99, "method": "ping" }).to_string();
    let (st, http_ping) = send_http(mcp_addr, "POST", "/mcp", Some(&ping_req));
    assert_eq!(st, 200);
    assert_eq!(http_ping["id"], 99);
    assert_eq!(http_ping["result"], json!({}));

    let list_req = json!({ "jsonrpc": "2.0", "id": 100, "method": "tools/list" }).to_string();
    let (st2, http_list) = send_http(mcp_addr, "POST", "/mcp", Some(&list_req));
    assert_eq!(st2, 200);
    assert_eq!(http_list["result"]["tools"].as_array().unwrap().len(), 2);

    let exec_req = json!({
        "jsonrpc": "2.0",
        "id": 101,
        "method": "tools/call",
        "params": { "name": "execute", "arguments": { "code": "21 * 2" } }
    })
    .to_string();
    let (st3, http_exec) = send_http(mcp_addr, "POST", "/mcp", Some(&exec_req));
    assert_eq!(st3, 200);
    assert_eq!(http_exec["result"]["isError"], false);
    let http_env: Value =
        serde_json::from_str(http_exec["result"]["content"][0]["text"].as_str().unwrap()).unwrap();
    assert_eq!(http_env["ok"], true);
    assert_eq!(http_env["result"], 42);

    http_mcp.shutdown();
}

#[test]
fn test_mcp_tt_trace_slice_threads_and_run_threads() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut server = McpServer::new(&root, None).expect("McpServer::new");

    let work_dir =
        std::env::temp_dir().join(format!("runidbg_mcp_slice_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).expect("create temp work_dir");

    let tape_path = work_dir.join("session.rtape");
    let single_dir = work_dir.join("single_slice");
    let single_rtrace = work_dir.join("single_slice.rtrace");
    let per_thread_dir = work_dir.join("per_thread_slice");
    let per_thread_rtrace = work_dir.join("per_thread_slice.rtrace");
    let rtrace_only = work_dir.join("rtrace_only.rtrace");

    let tape_lit = serde_json::to_string(&tape_path.to_string_lossy()).unwrap();
    let single_dir_lit = serde_json::to_string(&single_dir.to_string_lossy()).unwrap();
    let single_rtrace_lit = serde_json::to_string(&single_rtrace.to_string_lossy()).unwrap();
    let pt_dir_lit = serde_json::to_string(&per_thread_dir.to_string_lossy()).unwrap();
    let pt_rtrace_lit = serde_json::to_string(&per_thread_rtrace.to_string_lossy()).unwrap();
    let rtrace_only_lit = serde_json::to_string(&rtrace_only.to_string_lossy()).unwrap();

    // 1-4. runThreads + record Time-Travel tape + single-thread & per-thread tt.traceSlice + listThreads + SIMD/NZCV dump + calltree + diff
    let res = mcp_exec(
        &mut server,
        1,
        json!({
            "code": format!(r#"
                S.emu = Emu.create();
                S.mod = S.emu.load(cwd + "/samples/libstatic-webp.so");
                const slices = S.emu.runThreads(1000);

                const fnAddr = S.mod.symbol("WebPGetDecoderVersion");
                // movi v0.16b, #0x42; subs x1, x0, x0; nop; ret
                S.emu.mem.patch(fnAddr, new Uint8Array([
                    0x40, 0xe4, 0x02, 0x4f,
                    0x01, 0x00, 0x00, 0xeb,
                    0x1f, 0x20, 0x03, 0xd5,
                    0xc0, 0x03, 0x5f, 0xd6,
                ]));

                S.emu.record.start();
                S.emu.call(fnAddr);
                S.emu.record.bookmark("after_webp");
                const recStop = S.emu.record.stop({tape_lit});
                const endInsn = recStop.timeline.endInsn;
                S.endInsn = endInsn;

                S.tt = Emu.openTimeTravel({tape_lit});
                const seek0 = S.tt.seekInsn(0);

                const singleSlice = S.tt.traceSlice({{
                    startInsn: 0,
                    endInsn,
                    level: "full",
                    traceSimd: true,
                    perThread: false,
                    outDir: {single_dir_lit},
                    outRtrace: {single_rtrace_lit},
                    allowRanges: [[S.mod.base, S.mod.base + S.mod.size]]
                }});
                const cursorAfterDirect = S.tt.currentInsn();
                S.tt.seekInsn(0);

                const threadsV1 = Trace.listThreads({single_rtrace_lit});
                const threadsRaw = Trace.listThreads(singleSlice.idxPath);

                // Independent handle slicing leaves S.tt cursor untouched
                const tt2 = Emu.openTimeTravel({tape_lit});
                const ptSlice = tt2.traceSlice({{
                    startInsn: 0,
                    endInsn,
                    level: "full",
                    traceSimd: true,
                    perThread: true,
                    outDir: {pt_dir_lit},
                    outRtrace: {pt_rtrace_lit}
                }});
                tt2.close();
                const cursorAfterIndependent = S.tt.currentInsn();
                const firstTid = ptSlice.threads[0].tid;

                const dirThreads = Trace.listThreads({pt_dir_lit});
                const v2Threads = Trace.listThreads({pt_rtrace_lit});

                const rDir = Trace.open({pt_dir_lit}, {{ tid: firstTid }});
                const inspectDir = rDir.dump({{ limit: 20 }});
                rDir.close();

                const rV2 = Trace.open({pt_rtrace_lit}, {{ tid: firstTid }});
                const inspectV2 = rV2.dump({{ limit: 20 }});
                const ct = rV2.calltree({{ minInsns: 1 }});
                rV2.close();

                // outDir omitted + outRtrace provided (auto temp dir cleaned up)
                const rtraceOnlySlice = S.tt.traceSlice({{
                    startInsn: 0,
                    endInsn,
                    level: "full",
                    outRtrace: {rtrace_only_lit}
                }});

                const diff = Trace.diff({pt_dir_lit}, {pt_rtrace_lit});

                return {{
                    slices,
                    endInsn,
                    seek0Insn: seek0.insn,
                    cursorAfterDirect,
                    cursorAfterIndependent,
                    singleSlice,
                    threadsV1,
                    threadsRaw,
                    ptSlice,
                    firstTid,
                    dirThreads,
                    v2Threads,
                    inspectDir,
                    inspectV2,
                    ctTotalRecords: ct.totalRecords,
                    rtraceOnlyOutDir: rtraceOnlySlice.outDir ?? null,
                    rtraceOnlyPath: rtraceOnlySlice.rtracePath ?? null,
                    diffCommonPrefix: diff.commonPrefixInsns,
                    diffFirstControl: diff.firstControlDivergenceIdx
                }};
            "#)
        }),
    );
    let r = &res["result"];
    assert!(r["slices"].is_number());
    let end_insn = r["endInsn"].as_u64().expect("endInsn");
    assert!(end_insn >= 1);
    assert_eq!(r["seek0Insn"], 0);
    assert_eq!(r["cursorAfterDirect"], end_insn);
    assert_eq!(
        r["cursorAfterIndependent"], 0,
        "independent handle slice must not disturb S.tt cursor"
    );
    assert_eq!(r["singleSlice"]["perThread"], false);
    assert!(r["singleSlice"]["recordedInsns"].as_u64().unwrap() >= 1);
    let single_idx = r["singleSlice"]["idxPath"].as_str().expect("idxPath");
    assert!(std::path::Path::new(single_idx).is_file());
    assert!(single_rtrace.is_file());

    assert_eq!(r["threadsV1"].as_array().unwrap().len(), 1);
    assert_eq!(r["threadsV1"][0]["tid"], 0);
    assert_eq!(r["threadsV1"][0]["hasExt"], true);
    assert_eq!(r["threadsRaw"].as_array().unwrap().len(), 1);
    assert_eq!(r["threadsRaw"][0]["tid"], 0);

    assert_eq!(r["ptSlice"]["perThread"], true);
    assert!(
        r["ptSlice"]["threads"][0]["recordedInsns"]
            .as_u64()
            .unwrap()
            >= 1
    );
    let first_tid = r["firstTid"].as_u64().expect("first tid");
    assert!(per_thread_dir.join("threads.json").is_file());
    assert!(per_thread_rtrace.is_file());

    assert_eq!(r["dirThreads"][0]["tid"], first_tid);
    assert_eq!(r["dirThreads"][0]["hasExt"], true);
    assert_eq!(r["v2Threads"][0]["tid"], first_tid);
    assert_eq!(r["v2Threads"][0]["hasExt"], true);

    let dir_lines = r["inspectDir"]["lines"].as_array().expect("lines array");
    assert!(
        dir_lines
            .iter()
            .any(|l| l.as_str().unwrap_or("").contains("[SIMD]")),
        "expected [SIMD] line in dump: {dir_lines:?}"
    );
    assert!(
        dir_lines
            .iter()
            .any(|l| l.as_str().unwrap_or("").contains("[NZCV]")),
        "expected [NZCV] line in dump: {dir_lines:?}"
    );
    assert!(
        r["inspectDir"]["simdDeltas"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "expected structured simdDeltas: {}",
        r["inspectDir"]
    );
    assert!(
        r["inspectDir"]["nzcv"]
            .as_array()
            .is_some_and(|a| !a.is_empty()),
        "expected structured nzcv: {}",
        r["inspectDir"]
    );
    assert_eq!(
        r["inspectV2"]["totalRecords"],
        r["inspectDir"]["totalRecords"]
    );
    assert_eq!(r["inspectV2"]["simdDeltas"], r["inspectDir"]["simdDeltas"]);
    assert_eq!(r["inspectV2"]["nzcv"], r["inspectDir"]["nzcv"]);

    assert!(r["ctTotalRecords"].as_u64().unwrap() >= 1);
    assert!(rtrace_only.is_file());
    assert!(r["rtraceOnlyOutDir"].is_null());
    assert!(r["diffCommonPrefix"].as_u64().unwrap() >= 1);
    assert!(r["diffFirstControl"].is_null());

    // 5. Validation & post-close error checks
    let _ = mcp_exec_err(
        &mut server,
        2,
        json!({ "code": "S.tt.traceSlice({ startInsn: S.endInsn, endInsn: 0 })" }),
    );
    let _ = mcp_exec_err(
        &mut server,
        3,
        json!({ "code": "S.tt.traceSlice({ startInsn: 0, endInsn: S.endInsn, allowRanges: [[0x2000, 0x2000]] })" }),
    );
    let closed = mcp_exec(&mut server, 4, json!({ "code": "S.tt.close()" }));
    assert_eq!(closed["result"], true);
    let _ = mcp_exec_err(
        &mut server,
        5,
        json!({ "code": "S.tt.traceSlice({ startInsn: 0, endInsn: S.endInsn })" }),
    );

    let _ = std::fs::remove_dir_all(&work_dir);
}

#[test]
fn test_mcp_emu_trace_call_per_thread_dir_and_simd() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut server = McpServer::new(&root, None).expect("McpServer::new");

    let work_dir = std::env::temp_dir().join(format!(
        "runidbg_mcp_trace_call_pt_simd_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&work_dir);
    std::fs::create_dir_all(&work_dir).expect("create temp work_dir");
    let trace_dir = work_dir.join("pt_simd_trace");
    let trace_dir_lit = serde_json::to_string(&trace_dir.to_string_lossy()).unwrap();

    // Patch WebPGetDecoderVersion with NEON + flag-setting instructions, trace with perThread + dir + traceSimd,
    // and verify on-disk layout, Trace.listThreads, tr.dump() SIMD/NZCV lines & structured fields, plus tr.simdDeltas/nzcvDelta.
    let res = mcp_exec(
        &mut server,
        1,
        json!({
            "code": format!(r#"
                const e = Emu.create();
                const m = e.load(cwd + "/samples/libstatic-webp.so");
                const addr = m.symbol("WebPGetDecoderVersion");
                const bytes = Emu.asm([
                    "movi v0.16b, #0x42",
                    "movi v1.16b, #0x11",
                    "eor v2.16b, v0.16b, v1.16b",
                    "subs x1, x0, x0",
                    "mov x0, #0x1337",
                    "ret",
                ].join("\n"), addr);
                e.mem.patch(addr, bytes);

                e.trace.start({{
                    level: "full",
                    perThread: true,
                    dir: {trace_dir_lit},
                    traceSimd: true
                }});
                const retval = m.call("WebPGetDecoderVersion");
                const stats = e.trace.stop();

                const list = Trace.listThreads({trace_dir_lit});
                const mainTid = stats.threads[0].tid;

                const r = Trace.open({trace_dir_lit}, {{ tid: mainTid }});
                const dumped = r.dump({{ limit: 20 }});
                let q2Hex = null;
                let sawZc = false;
                for (let i = 0; i < r.totalInsns; i++) {{
                    for (const s of r.simdDeltas(i)) {{
                        if (s.reg === 2) q2Hex = s.hex128;
                    }}
                    const nz = r.nzcvDelta(i);
                    if (nz && nz.z && nz.c) sawZc = true;
                }}
                r.close();

                return {{ retval, stats, list, mainTid, dumped, q2Hex, sawZc }};
            "#)
        }),
    );

    let r = &res["result"];
    assert_eq!(r["retval"], json!(0x1337));
    assert_eq!(r["stats"]["perThread"], json!(true));
    assert!(r["stats"]["records"].as_u64().unwrap() >= 6);
    assert!(r["stats"]["extRecords"].as_u64().unwrap() >= 4);
    let traced_threads = r["stats"]["threads"].as_array().expect("stats.threads");
    assert_eq!(traced_threads.len(), 1);
    let main_tid = r["mainTid"].as_u64().expect("main tid");

    // On-disk per-thread files (threads.json + tid_<tid>.idx/.ext)
    assert!(trace_dir.join("threads.json").is_file());
    assert!(trace_dir.join(format!("tid_{main_tid}.idx")).is_file());
    assert!(trace_dir.join(format!("tid_{main_tid}.ext")).is_file());

    // Trace.listThreads
    assert_eq!(r["list"].as_array().unwrap().len(), 1);
    assert_eq!(r["list"][0]["tid"], json!(main_tid));
    assert_eq!(r["list"][0]["hasExt"], json!(true));

    // tr.dump() SIMD & NZCV lines + structured fields
    let dumped = &r["dumped"];
    assert!(dumped["returned"].as_u64().unwrap() >= 6);
    let lines = dumped["lines"].as_array().expect("lines array");
    assert!(
        lines
            .iter()
            .any(|l| l.as_str().unwrap_or("").contains("[SIMD]")),
        "expected [SIMD] line in dump: {lines:?}"
    );
    assert!(
        lines
            .iter()
            .any(|l| l.as_str().unwrap_or("").contains("[NZCV]")),
        "expected [NZCV] line in dump: {lines:?}"
    );
    let simd_deltas = dumped["simdDeltas"].as_array().expect("simdDeltas");
    assert!(
        simd_deltas.iter().any(|d| d["regId"] == json!(2)
            && d["reg"] == json!("q2")
            && d["valueHex"] == json!("0x5353535353535353_5353535353535353")),
        "expected Q2=0x53..53 in simdDeltas, got: {simd_deltas:?}"
    );
    let nzcv = dumped["nzcv"].as_array().expect("nzcv");
    assert!(
        nzcv.iter()
            .any(|n| n["nzcv"] == json!(0x6000_0000u64) && n["flags"] == json!("-ZC-")),
        "expected NZCV -ZC- in nzcv, got: {nzcv:?}"
    );

    // Cross-check via r.simdDeltas(i) & r.nzcvDelta(i)
    assert_eq!(r["q2Hex"], json!("0x53535353535353535353535353535353"));
    assert_eq!(r["sawZc"], json!(true));

    let _ = std::fs::remove_dir_all(&work_dir);
}
