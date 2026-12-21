use oktin_daemon::{serve_server, DaemonState};
use oktin_edge::{CommercialGateway, EdgeServer, TenantProfile};
use oktin_hw::HardwareProfile;
use oktin_ipc::IpcServer;
use oktin_loader::open_model_auto;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn temp_path(name: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("time")
        .as_nanos();
    std::env::temp_dir().join(format!("oktin_edge_test_{name}_{nanos}.{ext}"))
}

fn write_tiny_safetensors(name: &str) -> PathBuf {
    let dir = temp_path(name, "dir");
    std::fs::create_dir_all(&dir).expect("mkdir");
    let cfg = r#"{"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"intermediate_size":128,"vocab_size":256,"rms_norm_eps":1e-6,"rope_theta":10000.0}"#;
    std::fs::write(dir.join("config.json"), cfg).expect("write config.json");

    let specs: &[(&str, &[usize])] = &[
        ("model.embed_tokens.weight", &[256, 64]),
        ("model.layers.0.input_layernorm.weight", &[64]),
        ("model.layers.0.self_attn.q_proj.weight", &[64, 64]),
        ("model.layers.0.self_attn.k_proj.weight", &[64, 64]),
        ("model.layers.0.self_attn.v_proj.weight", &[64, 64]),
        ("model.layers.0.self_attn.o_proj.weight", &[64, 64]),
        ("model.layers.0.post_attention_layernorm.weight", &[64]),
        ("model.layers.0.mlp.gate_proj.weight", &[128, 64]),
        ("model.layers.0.mlp.up_proj.weight", &[128, 64]),
        ("model.layers.0.mlp.down_proj.weight", &[64, 128]),
        ("model.norm.weight", &[64]),
    ];
    let mut header_entries = Vec::new();
    let mut data = Vec::new();
    for &(tname, shape) in specs {
        let count: usize = shape.iter().product();
        let start = data.len();
        let val_bits: u16 = if tname.contains("norm") {
            0x3F80
        } else {
            0x3C00
        };
        for _ in 0..count {
            data.extend_from_slice(&val_bits.to_le_bytes());
        }
        let end = data.len();
        let shape_str = shape
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        header_entries.push(format!(
            "\"{tname}\":{{\"dtype\":\"BF16\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
        ));
    }
    let header = format!("{{{}}}", header_entries.join(","));
    let hbytes = header.as_bytes();
    let mut file_bytes = Vec::with_capacity(8 + hbytes.len() + data.len());
    file_bytes.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(hbytes);
    file_bytes.extend_from_slice(&data);
    let model_path = dir.join("model.safetensors");
    std::fs::write(&model_path, &file_bytes).expect("write model.safetensors");
    model_path
}

#[test]
fn test_edge_sidecar_http_openai_bridge_and_metering() {
    let sock = temp_path("edge_integ", "sock");
    let model_path = write_tiny_safetensors("edge_integ");
    let loader = open_model_auto(&model_path).expect("open tiny safetensors");
    let server = IpcServer::bind_at(&sock).expect("bind UDS");
    let state = Arc::new(DaemonState::with_loader(
        HardwareProfile::detect(),
        Some(loader),
        None,
        "tiny-test-bf16".to_string(),
    ));

    thread::spawn(move || {
        let _ = serve_server(server, state);
    });
    thread::sleep(Duration::from_millis(30));

    // Configure Edge Gateway
    let mut gw = CommercialGateway::new(&sock);
    gw.register_key(
        "sk-test-edge-key",
        TenantProfile {
            tenant_id: "edge-corp".to_string(),
            rps_limit: 50.0,
            price_per_1m_tokens: 2.0,
        },
    );

    let edge = EdgeServer::bind("127.0.0.1:0".parse().unwrap(), Arc::new(gw)).expect("bind edge");
    let edge_addr = edge.local_addr().expect("local addr");
    thread::spawn(move || {
        let _ = edge.serve();
    });
    thread::sleep(Duration::from_millis(30));

    // 1. GET /healthz (No auth required)
    {
        let mut stream = TcpStream::connect(edge_addr).expect("connect");
        let req = "GET /healthz HTTP/1.1\r\nHost: localhost\r\n\r\n";
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
        assert!(resp.contains("{\"status\":\"ok\"}"));
    }

    // 2. POST /v1/chat/completions without auth (Must return 401 Unauthorized)
    {
        let mut stream = TcpStream::connect(edge_addr).expect("connect");
        let body = "{\"model\":\"tiny-test-bf16\",\"messages\":[{\"role\":\"user\",\"content\":\"halo\"}]}";
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 401 Unauthorized"));
        assert!(resp.contains("unauthorized"));
    }

    // 3. POST /v1/chat/completions (Buffered JSON with valid Bearer key)
    {
        let mut stream = TcpStream::connect(edge_addr).expect("connect");
        let body = "{\"model\":\"tiny-test-bf16\",\"messages\":[{\"role\":\"user\",\"content\":\"Oktin Edge Test\"}]}";
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-test-edge-key\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
        assert!(resp.contains("chat.completion"));
        assert!(resp.contains("\"usage\":"));
    }

    // 4. POST /v1/chat/completions (SSE Streaming)
    {
        let mut stream = TcpStream::connect(edge_addr).expect("connect");
        let body = "{\"model\":\"tiny-test-bf16\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"SSE stream test\"}]}";
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-test-edge-key\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
        assert!(resp.contains("text/event-stream"));
        assert!(resp.contains("data: [DONE]"));
    }

    // 5. GET /v1/metering (Verify token usage recorded and billed)
    {
        let mut stream = TcpStream::connect(edge_addr).expect("connect");
        let req = "GET /v1/metering HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer sk-test-edge-key\r\n\r\n";
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
        assert!(resp.contains("\"tenant_id\":\"edge-corp\""));
        assert!(resp.contains("\"total_requests\":2"));
    }

    // 6. Test loopback no-auth mode for local OpenCode integration
    {
        let mut gw2 = CommercialGateway::new(&sock);
        gw2.set_loopback_no_auth(true);
        let edge_noauth = EdgeServer::bind("127.0.0.1:0".parse().unwrap(), Arc::new(gw2))
            .expect("bind edge noauth");
        let edge_noauth_addr = edge_noauth.local_addr().expect("local addr");
        thread::spawn(move || {
            let _ = edge_noauth.serve();
        });
        thread::sleep(Duration::from_millis(30));

        let mut stream = TcpStream::connect(edge_noauth_addr).expect("connect");
        let body = "{\"model\":\"tiny-test-bf16\",\"messages\":[{\"role\":\"user\",\"content\":\"opencode local\"}]}";
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        stream.write_all(req.as_bytes()).expect("write");
        let mut resp = String::new();
        stream.read_to_string(&mut resp).expect("read");
        assert!(resp.starts_with("HTTP/1.1 200 OK"));
        assert!(resp.contains("chat.completion"));
    }

    let _ = std::fs::remove_file(&sock);
    if let Some(dir) = model_path.parent() {
        let _ = std::fs::remove_dir_all(dir);
    }
}
