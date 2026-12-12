#![cfg(feature = "js")]

use std::path::Path;

use runidbg_arm64_emu_tracer::script::{write_type_definitions, JsRunner};

#[test]
fn js_mem_vfs_snapshot_and_helpers() {
    let script = r#"
        if (args.length !== 2 || args[0] !== "hello" || args[1] !== "42") {
            throw new Error("unexpected args: " + JSON.stringify(args));
        }

        const emu = Emu.create({ packageName: "com.test.js", hleAccel: true });

        // Memory read/write
        const buf = emu.mem.alloc(128);
        if (buf === 0) throw new Error("alloc failed");

        emu.mem.writeCString(buf, "runidbg-quickjs");
        const s = emu.mem.readCString(buf);
        if (s !== "runidbg-quickjs") throw new Error("readCString mismatch: " + s);

        emu.mem.writeU32(buf + 32, 0xdeadbeef);
        if (emu.mem.readU32(buf + 32) !== 0xdeadbeef) {
            throw new Error("readU32 mismatch");
        }

        const bigVal = 0x1122334455667788n;
        emu.mem.writeU64(buf + 40, bigVal);
        if (emu.mem.readU64(buf + 40) !== bigVal) {
            throw new Error("readU64 mismatch: " + emu.mem.readU64(buf + 40));
        }

        const raw = new Uint8Array([0xde, 0xad, 0xbe, 0xef]);
        emu.mem.writeBytes(buf + 64, raw);
        const got = emu.mem.readBytes(buf + 64, 4);
        if (hex(got) !== "deadbeef") throw new Error("hex/readBytes mismatch: " + hex(got));

        // Snapshot & restore
        const snap = emu.snapshot();
        emu.mem.writeU32(buf + 32, 0x12345678);
        if (emu.mem.readU32(buf + 32) !== 0x12345678) throw new Error("mutate failed");
        emu.restore(snap);
        if (emu.mem.readU32(buf + 32) !== 0xdeadbeef) {
            throw new Error("snapshot restore failed");
        }

        // VFS
        emu.vfs.setProperty("ro.product.model", "Pixel 8 Pro");
        emu.vfs.writeFile("/data/local/tmp/test.txt", "hello-vfs");
        const fileBytes = emu.vfs.readFile("/data/local/tmp/test.txt");
        if (!fileBytes || fileBytes.length !== 9) {
            throw new Error("vfs readFile text mismatch");
        }
        emu.vfs.writeFile("/data/local/tmp/bin.dat", new Uint8Array([1, 2, 3, 4]));
        const binBytes = emu.vfs.readFile("/data/local/tmp/bin.dat");
        if (!binBytes || hex(binBytes) !== "01020304") {
            throw new Error("vfs readFile bytes mismatch");
        }
        if (emu.vfs.readFile("/nonexistent/path") !== null) {
            throw new Error("expected null for missing vfs file");
        }

        // JNI object helpers
        const sRef = emu.jni.newString("jni-str");
        if (emu.jni.getString(sRef) !== "jni-str") {
            throw new Error("jni string roundtrip failed");
        }
        const bRef = emu.jni.newByteArray(new Uint8Array([0xaa, 0xbb, 0xcc]));
        const bOut = emu.jni.getBytes(bRef);
        if (!bOut || hex(bOut) !== "aabbcc") {
            throw new Error("jni byteArray roundtrip failed");
        }
        const objRef = emu.jni.newObject("android/content/Context", { tag: "demo", code: 7 });
        if (objRef === 0) throw new Error("newObject failed");

        console.log("js_mem_vfs_snapshot_and_helpers OK", hex(raw));
    "#;

    JsRunner::run_source_with_args(script, &["hello".to_string(), "42".to_string()])
        .expect("JS core API test failed");

    // Verify init-types writes valid d.ts
    let tmp_dir = std::env::temp_dir().join("runidbg_js_types_test");
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let dts_path = write_type_definitions(&tmp_dir).unwrap();
    let content = std::fs::read_to_string(&dts_path).unwrap();
    assert!(content.contains("declare namespace Emu"));
    assert!(content.contains("interface JniNamespace"));
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn js_conscrypt_jni_call_native_and_trace() {
    if !Path::new("samples/libconscrypt_jni.so").exists() {
        return;
    }

    let script = r#"
        const emu = Emu.create({ packageName: "com.example.jsconscrypt" });
        const mod = emu.load("samples/libconscrypt_jni.so");
        if (!mod.base || !mod.size) throw new Error("invalid module info");

        const ver = emu.jniOnLoad(mod);
        if (ver !== 0x00010006) {
            throw new Error("unexpected JNI_OnLoad version: " + ver);
        }

        const natives = emu.jni.registeredNatives();
        if (natives.length < 300) {
            throw new Error("expected >= 300 registered natives, got " + natives.length);
        }

        emu.trace.start({ level: "reg_delta", capacity: 65536 });
        const randArr = emu.jni.newByteArray(new Uint8Array(16));
        emu.jni.callNative("org/conscrypt/NativeCrypto", "RAND_bytes", [randArr]);
        const stats = emu.trace.stop();

        const out = emu.jni.getBytes(randArr);
        if (!out || out.length !== 16) throw new Error("RAND_bytes output missing");
        let nonZero = 0;
        for (let i = 0; i < out.length; i++) {
            if (out[i] !== 0) nonZero++;
        }
        if (nonZero === 0) throw new Error("RAND_bytes returned all zeros");
        if (stats.records === 0) throw new Error("expected non-zero trace records");

        console.log("Conscrypt RAND_bytes:", hex(out), "trace records:", stats.records);
    "#;

    JsRunner::run_source(script).expect("JS Conscrypt test failed");
}

#[test]
fn js_cronet_jni_hooks_and_lifecycle() {
    if !Path::new("samples/libcronet.so").exists() {
        return;
    }

    let script = r#"
        const emu = Emu.create({ packageName: "com.example.jscronet" });

        let splitLoaderCalled = 0;
        let unhandledCount = 0;

        emu.jni.hook("org/chromium/base/JNIUtils", {
            getSplitClassLoader(name) {
                splitLoaderCalled++;
                // Test re-entrant JNI object allocation inside a JS JNI hook!
                return emu.jni.newObject("java/lang/ClassLoader", { split: String(name) });
            },
        });

        emu.jni.hook("internal/org/jni_zero/JniInit", {
            init() {
                const emptyMap = emu.jni.newObject("java/util/Collections$EmptyMap");
                return [emptyMap, null];
            },
        });

        emu.jni.onUnhandled((info) => {
            unhandledCount++;
            return null;
        });

        const mod = emu.load("samples/libcronet.so");
        const ver = emu.jniOnLoad(mod);
        if (ver !== 0x00010006) {
            throw new Error("unexpected Cronet JNI_OnLoad version: " + ver);
        }

        const exports = mod.exports();
        if (!exports.includes("Cronet_Engine_Create")) {
            throw new Error("missing Cronet_Engine_Create export");
        }

        const engine = mod.call("Cronet_Engine_Create");
        if (!engine) throw new Error("Cronet_Engine_Create returned 0");

        const verPtr = mod.call("Cronet_Engine_GetVersionString", engine);
        const verStr = emu.mem.readCString(verPtr);
        if (!verStr.startsWith("143.0.")) {
            throw new Error("unexpected Cronet version: " + verStr);
        }

        const params = mod.call("Cronet_EngineParams_Create");
        const langAddr = emu.mem.alloc(64);
        emu.mem.writeCString(langAddr, "zh-CN,en-US;q=0.9");
        mod.call("Cronet_EngineParams_accept_language_set", params, langAddr);
        const gotLangPtr = mod.call("Cronet_EngineParams_accept_language_get", params);
        const gotLang = emu.mem.readCString(gotLangPtr);
        if (gotLang !== "zh-CN,en-US;q=0.9") {
            throw new Error("accept_language mismatch: " + gotLang);
        }

        mod.call("Cronet_EngineParams_Destroy", params);
        mod.call("Cronet_Engine_Destroy", engine);

        console.log("Cronet JS OK:", verStr, "splitLoaderCalled:", splitLoaderCalled, "unhandled:", unhandledCount);
    "#;

    JsRunner::run_source(script).expect("JS Cronet test failed");
}

#[test]
fn js_v2_hook_attach_replace_and_regs() {
    if !Path::new("samples/libstatic-webp.so").exists() {
        return;
    }

    let script = r#"
        const emu = Emu.create({ packageName: "com.example.v2hooks" });
        const mod = emu.load("samples/libstatic-webp.so");
        const fnAddr = mod.symbol("WebPGetDecoderVersion");
        if (!fnAddr) throw new Error("WebPGetDecoderVersion not found");

        const origVer = mod.call("WebPGetDecoderVersion");
        if (origVer === 0) throw new Error("expected non-zero WebP version");

        // 1. emu.hook.attach (onEnter + onLeave + this state + retval override)
        let entered = 0;
        let left = 0;
        let seenOrig = 0;
        const h1 = emu.hook.attach(fnAddr, {
            onEnter(ctx) {
                entered++;
                this.marker = "webp-enter";
                if (ctx.pc !== fnAddr) throw new Error("unexpected pc in onEnter");
            },
            onLeave(ctx) {
                left++;
                if (this.marker !== "webp-enter") throw new Error("this state lost");
                seenOrig = ctx.retval;
                ctx.retval = 0x01020304;
            },
        });

        const hookedVer = mod.call("WebPGetDecoderVersion");
        if (entered !== 1 || left !== 1) {
            throw new Error(`attach counts wrong: entered=${entered} left=${left} hookedVer=0x${hookedVer.toString(16)}`);
        }
        if (seenOrig !== origVer) throw new Error("onLeave saw wrong retval");
        if (hookedVer !== 0x01020304) throw new Error("retval override failed: " + hookedVer);

        // Detach attach hook -> original behavior restored
        if (!h1.detach()) throw new Error("h1.detach() returned false");
        if (mod.call("WebPGetDecoderVersion") !== origVer) {
            throw new Error("after detach, version did not restore");
        }

        // 2. emu.hook.replace
        let replaceHits = 0;
        const h2 = emu.hook.replace(fnAddr, (ctx) => {
            replaceHits++;
            return 0x778899;
        });
        const repVal = mod.call("WebPGetDecoderVersion");
        if (repVal !== 0x778899 || replaceHits !== 1) {
            throw new Error(`hook.replace failed: repVal=0x${repVal.toString(16)} hits=${replaceHits}`);
        }
        h2.detach();
        if (mod.call("WebPGetDecoderVersion") !== origVer) {
            throw new Error("after replace detach, version did not restore");
        }

        // 3. Top-level emu.regs
        emu.regs.set("x1", 0x123456);
        if (emu.regs.get("x1") !== 0x123456) throw new Error("regs.get/set failed");
        const dump = emu.regs.dump();
        if (dump.x1 !== 0x123456 || typeof dump.sp !== "number") {
            throw new Error("regs.dump failed");
        }

        console.log("V2 attach/replace/regs OK, origVer=0x" + origVer.toString(16));
    "#;

    JsRunner::run_source(script).expect("JS V2 attach/replace/regs test failed");
}

#[test]
fn js_v2_code_mem_hooks_scan_and_patch() {
    if !Path::new("samples/libstatic-webp.so").exists() {
        return;
    }

    let script = r#"
        const emu = Emu.create({ packageName: "com.example.v2scan" });
        const mod = emu.load("samples/libstatic-webp.so");
        const fnAddr = mod.symbol("WebPGetDecoderVersion");

        // 1. Wildcard pattern scan on module code
        const first8 = emu.mem.readBytes(fnAddr, 8);
        const h = hex(first8);
        const pat = `${h.slice(0,2)} ${h.slice(2,4)} ?? ${h.slice(6,8)} ${h.slice(8,10)} ?? ${h.slice(12,14)} ${h.slice(14,16)}`;
        const hits = emu.mem.scan(mod.base, mod.size, pat);
        if (!hits.includes(fnAddr)) {
            throw new Error("mem.scan did not find WebPGetDecoderVersion");
        }

        // 2. Single-address code hook with once: true
        let codeHits = 0;
        const ch = emu.hook.code(fnAddr, (ctx, pc, size) => {
            codeHits++;
            if (pc !== fnAddr || size !== 4) throw new Error("unexpected code hook pc/size");
        }, { once: true });
        mod.call("WebPGetDecoderVersion");
        mod.call("WebPGetDecoderVersion");
        if (codeHits !== 1) throw new Error("code hook once failed: " + codeHits);
        ch.detach();

        // 3. Memory write watchpoint on WebPGetInfo width output pointer
        const webpData = new Uint8Array([
            82, 73, 70, 70, 44, 0, 0, 0, 87, 69, 66, 80, 86, 80, 56, 76,
            31, 0, 0, 0, 47, 1, 64, 0, 0, 31, 32, 16, 72, 218, 31, 122,
            141, 249, 23, 16, 20, 249, 63, 218, 252, 7, 95, 36, 224, 7,
            8, 17, 253, 15, 1, 0,
        ]);
        const dataAddr = emu.mem.alloc(webpData.length);
        const wAddr = emu.mem.alloc(4);
        const hAddr = emu.mem.alloc(4);
        emu.mem.writeBytes(dataAddr, webpData);

        let writeSeen = 0;
        let writtenVal = -1;
        const mh = emu.hook.mem([wAddr, wAddr + 3], { write: true }, (ctx, access, addr, size, val) => {
            if (access === "write" && addr === wAddr) {
                writeSeen++;
                writtenVal = val;
            }
        });
        const ok = mod.call("WebPGetInfo", dataAddr, webpData.length, wAddr, hAddr);
        mh.detach();
        if (ok !== 1 || writeSeen === 0 || writtenVal !== 2) {
            throw new Error(`mem watchpoint failed: ok=${ok} writeSeen=${writeSeen} val=${writtenVal}`);
        }

        // 4. Patch RX code directly: mem.ret & mem.nop
        const nopBuf = emu.mem.alloc(16);
        emu.mem.nop(nopBuf, 2);
        if (hex(emu.mem.readBytes(nopBuf, 8)) !== "1f2003d51f2003d5") {
            throw new Error("mem.nop encoding mismatch");
        }

        emu.mem.ret(fnAddr, 0xcafe);
        const patched = mod.call("WebPGetDecoderVersion");
        if (patched !== 0xcafe) {
            throw new Error("mem.ret patch failed: " + patched);
        }

        console.log("V2 scan/code/mem/patch OK, hits=" + hits.length);
    "#;

    JsRunner::run_source(script).expect("JS V2 scan/code/mem/patch test failed");
}

#[test]
fn js_v2_syscall_hook_fs_and_require() {
    if !Path::new("samples/libstatic-webp.so").exists() {
        return;
    }

    let tmp_dir = std::env::temp_dir().join("runidbg_v2_require_test");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Write a CommonJS helper module
    let helper_path = tmp_dir.join("helper.js");
    std::fs::write(
        &helper_path,
        r#"
        let loadCount = 0;
        loadCount++;
        module.exports = {
            magicByte: 0x42,
            getLoadCount: () => loadCount,
        };
        "#,
    )
    .unwrap();

    let out_file = tmp_dir.join("out.bin");
    let main_script = tmp_dir.join("main.js");
    let so_abs = std::fs::canonicalize("samples/libstatic-webp.so").unwrap();

    std::fs::write(
        &main_script,
        format!(
            r#"
            const h1 = require("./helper");
            const h2 = require("./helper.js");
            if (h1 !== h2 || h1.getLoadCount() !== 1) {{
                throw new Error("require cache failed");
            }}

            const emu = Emu.create({{ packageName: "com.example.v2sys" }});

            // Hook Linux ARM64 SYS_GETRANDOM (278) -> deterministic 0x42 bytes
            let getrandomCalls = 0;
            const sh = emu.hook.syscall(278, (ctx, nr) => {{
                getrandomCalls++;
                const len = ctx.x1;
                const filled = new Uint8Array(len);
                filled.fill(h1.magicByte);
                ctx.mem.writeBytes(ctx.x0, filled);
                return len;
            }});

            const mod = emu.load({so_path:?});
            const stubAddr = mod.symbol("WebPGetDecoderVersion");
            // Patch stub with: MOV X8, #278 (0xd28022c8); SVC #0 (0xd4000001); RET (0xd65f03c0)
            emu.mem.patch(stubAddr, new Uint8Array([
                0xc8, 0x22, 0x80, 0xd2,
                0x01, 0x00, 0x00, 0xd4,
                0xc0, 0x03, 0x5f, 0xd6,
            ]));

            const buf = emu.mem.alloc(16);
            const ret = mod.call("WebPGetDecoderVersion", buf, 16, 0);
            sh.detach();

            if (ret !== 16 || getrandomCalls !== 1) {{
                throw new Error(`SYS_GETRANDOM hook failed: ret=${{ret}} calls=${{getrandomCalls}}`);
            }}
            const out = emu.mem.readBytes(buf, 16);
            if (hex(out) !== "42".repeat(16)) {{
                throw new Error("unexpected deterministic getrandom bytes: " + hex(out));
            }}

            // Host fs read/write check
            const outPath = {out_path:?};
            fs.writeBytes(outPath, out);
            if (!fs.exists(outPath)) throw new Error("fs.exists false");
            const readBack = fs.readBytes(outPath);
            if (hex(readBack) !== hex(out)) throw new Error("fs read/write mismatch");

            console.log("V2 syscall/fs/require OK, getrandomCalls=" + getrandomCalls, "out=" + hex(out));
            "#,
            so_path = so_abs.to_string_lossy(),
            out_path = out_file.to_string_lossy(),
        ),
    )
    .unwrap();

    JsRunner::run_file(&main_script, &[]).expect("JS V2 syscall/fs/require test failed");
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn js_reentrant_hook_attach_and_detach_inside_callback() {
    let script = r#"
        const emu = Emu.create({ packageName: "com.test.reentrant", hleAccel: true });
        // 使用已映射的 r-xp cpu_init 页尾部放置两段测试用 ARM64 代码
        const codeBase = 0xdead1100;

        // outer(cb_addr, val): stp x29,x30,[sp,#-16]!; mov x2,x0; mov x0,x1; blr x2; ldp x29,x30,[sp],#16; ret
        const outer = codeBase;
        const outerInsns = [
            0xA9BF7BFD,
            0xAA0003E2,
            0xAA0103E0,
            0xD63F0040,
            0xA8C17BFD,
            0xD65F03C0,
        ];
        for (let i = 0; i < outerInsns.length; i++) {
            emu.mem.writeU32(outer + i * 4, outerInsns[i]);
        }

        // inner(val): add x0, x0, #10; ret
        const inner = codeBase + 0x40;
        emu.mem.writeU32(inner, 0x91002800);
        emu.mem.writeU32(inner + 4, 0xD65F03C0);

        let innerEnterHits = 0;
        let innerLeaveHits = 0;
        let innerHandle = null;

        const outerHandle = emu.hook.attach(outer, {
            onEnter(ctx) {
                const cbAddr = ctx.x0;
                // 关键回归测试：在 Hook 回调内再次调用 emu.hook.attach（原 bug 触发 RefCell already borrowed）
                innerHandle = emu.hook.attach(cbAddr, {
                    onEnter(c) {
                        innerEnterHits++;
                        if (c.x0 !== 32) {
                            throw new Error("expected inner arg 32, got " + c.x0);
                        }
                    },
                    onLeave(c) {
                        innerLeaveHits++;
                        // 32 + 10 = 42 -> 改写为 84，并验证回调内 detach 也不 panic
                        c.x0 = c.x0 * 2;
                        if (innerHandle) {
                            innerHandle.detach();
                            innerHandle = null;
                        }
                    },
                });
            },
        });

        const r1 = emu.call(outer, inner, 32);
        if (r1 !== 84 || innerEnterHits !== 1 || innerLeaveHits !== 1) {
            throw new Error(`reentrant attach failed: r1=${r1}, enter=${innerEnterHits}, leave=${innerLeaveHits}`);
        }

        outerHandle.detach();
        const r2 = emu.call(outer, inner, 32);
        if (r2 !== 42) {
            throw new Error(`after detach expected 42, got ${r2}`);
        }
    "#;

    JsRunner::run_source_with_args(script, &[])
        .expect("reentrant hook attach/detach inside callback failed");

    // 顺带验证 emu.load(path, { runInit: false }) + mod.runInit()
    if Path::new("samples/libstatic-webp.so").exists() {
        let init_script = r#"
            const emu = Emu.create({ packageName: "com.test.deferred_init" });
            const mod = emu.load("samples/libstatic-webp.so", { runInit: false });
            const verAddr = mod.symbol("WebPGetDecoderVersion");
            if (!verAddr) throw new Error("symbol missing before runInit");
            mod.runInit();
            if (mod.call("WebPGetDecoderVersion") === 0) {
                throw new Error("WebPGetDecoderVersion failed after deferred runInit");
            }
        "#;
        JsRunner::run_source_with_args(init_script, &[]).expect("deferred runInit test failed");
    }
}

#[test]
fn js_static_fields_and_char_array() {
    let script = r#"
        const emu = Emu.create({ packageName: "com.test.staticfields", hleAccel: true });

        // 1. newCharArray + getChars (UTF-16 [C)
        const arrRef = emu.jni.newCharArray("AB中");
        if (!arrRef) throw new Error("newCharArray returned 0");
        const chars = emu.jni.getChars(arrRef);
        if (!chars || chars.length !== 3 || chars[0] !== 0x41 || chars[1] !== 0x42 || chars[2] !== 0x4e2d) {
            throw new Error("getChars mismatch: " + JSON.stringify(Array.from(chars || [])));
        }

        // 2. setStaticField with [C (char[]) & int, plus dynamic hook for [C
        const secretRef = emu.jni.newCharArray("XYZ");
        emu.jni.setStaticField("com/example/Config", "SECRET", secretRef);
        emu.jni.setStaticField("com/example/Config", "VERSION", 77);
        if (emu.jni.getStaticField("com/example/Config", "VERSION") !== 77) {
            throw new Error("getStaticField VERSION mismatch");
        }

        emu.jni.hook("com/example/Dynamic", {
            DYN_CHARS() {
                return "OK";
            },
        });

        // 3. 通过真实 JNIEnv vtable 槽位调用 FindClass(6) / GetStaticFieldID(144) / GetStaticObjectField(145) / GetArrayLength(171) / GetCharArrayElements(185) / SetStaticIntField(159)
        const envPtr = emu.jni.envPtr;
        const vtable = Number(emu.mem.readU64(envPtr));
        const fnFindClass = Number(emu.mem.readU64(vtable + 6 * 8));
        const fnGetStaticFieldID = Number(emu.mem.readU64(vtable + 144 * 8));
        const fnGetStaticObjectField = Number(emu.mem.readU64(vtable + 145 * 8));
        const fnGetStaticIntField = Number(emu.mem.readU64(vtable + 150 * 8));
        const fnSetStaticIntField = Number(emu.mem.readU64(vtable + 159 * 8));
        const fnGetArrayLength = Number(emu.mem.readU64(vtable + 171 * 8));
        const fnGetCharArrayElements = Number(emu.mem.readU64(vtable + 185 * 8));

        const sBuf = emu.mem.alloc(256);
        const writeStr = (off, s) => { emu.mem.writeCString(sBuf + off, s); return sBuf + off; };
        const pClsCfg = writeStr(0, "com/example/Config");
        const pFieldSec = writeStr(32, "SECRET");
        const pSigCharArr = writeStr(48, "[C");
        const pFieldVer = writeStr(64, "VERSION");
        const pSigInt = writeStr(80, "I");
        const pClsDyn = writeStr(96, "com/example/Dynamic");
        const pFieldDyn = writeStr(128, "DYN_CHARS");

        const clsCfg = emu.call(fnFindClass, envPtr, pClsCfg);
        const fidSec = emu.call(fnGetStaticFieldID, envPtr, clsCfg, pFieldSec, pSigCharArr);
        const gotSecRef = emu.call(fnGetStaticObjectField, envPtr, clsCfg, fidSec);
        if (gotSecRef !== secretRef) {
            throw new Error(`GetStaticObjectField SECRET mismatch: got=${gotSecRef} expected=${secretRef}`);
        }
        const secLen = emu.call(fnGetArrayLength, envPtr, gotSecRef);
        if (secLen !== 3) throw new Error("expected [C length 3, got " + secLen);
        const elemPtr = emu.call(fnGetCharArrayElements, envPtr, gotSecRef, 0);
        const rawChars = emu.mem.readBytes(elemPtr, 6);
        if (hex(rawChars) !== "580059005a00") {
            throw new Error(`GetCharArrayElements mismatch: ${hex(rawChars)}`);
        }

        // GetStaticIntField + SetStaticIntField roundtrip
        const fidVer = emu.call(fnGetStaticFieldID, envPtr, clsCfg, pFieldVer, pSigInt);
        if (emu.call(fnGetStaticIntField, envPtr, clsCfg, fidVer) !== 77) {
            throw new Error("GetStaticIntField VERSION expected 77");
        }
        emu.call(fnSetStaticIntField, envPtr, clsCfg, fidVer, 99);
        if (emu.call(fnGetStaticIntField, envPtr, clsCfg, fidVer) !== 99) {
            throw new Error("SetStaticIntField roundtrip expected 99");
        }
        if (emu.jni.getStaticField("com/example/Config", "VERSION") !== 99) {
            throw new Error("JS getStaticField expected 99 after SetStaticIntField");
        }

        // Dynamic JS hook returning string for [C static field -> auto-converted to jcharArray
        const clsDyn = emu.call(fnFindClass, envPtr, pClsDyn);
        const fidDyn = emu.call(fnGetStaticFieldID, envPtr, clsDyn, pFieldDyn, pSigCharArr);
        const gotDynRef = emu.call(fnGetStaticObjectField, envPtr, clsDyn, fidDyn);
        const dynChars = emu.jni.getChars(gotDynRef);
        if (!dynChars || dynChars.length !== 2 || dynChars[0] !== 0x4f || dynChars[1] !== 0x4b) {
            throw new Error("dynamic [C hook failed: " + JSON.stringify(Array.from(dynChars || [])));
        }

        // 4. 对称测试：[I (int[]) / [J (long[]) + 实例字段 setField/getField & GetIntField/SetIntField
        const intArrRef = emu.jni.newIntArray([10, -20, 30]);
        const gotInts = emu.jni.getInts(intArrRef);
        if (!gotInts || gotInts.length !== 3 || gotInts[0] !== 10 || gotInts[1] !== -20 || gotInts[2] !== 30) {
            throw new Error("int[] roundtrip failed");
        }
        const longArrRef = emu.jni.newLongArray([1000n, 9007199254740993n]);
        const gotLongs = emu.jni.getLongs(longArrRef);
        if (!gotLongs || gotLongs.length !== 2 || gotLongs[0] !== 1000n || gotLongs[1] !== 9007199254740993n) {
            throw new Error("long[] roundtrip failed");
        }

        const fnGetFieldID = Number(emu.mem.readU64(vtable + 94 * 8));
        const fnGetIntField = Number(emu.mem.readU64(vtable + 100 * 8));
        const fnSetIntField = Number(emu.mem.readU64(vtable + 109 * 8));
        const obj = emu.jni.newObject("com/example/Config");
        emu.jni.setField(obj, "VERSION", 123);
        const fidInstVer = emu.call(fnGetFieldID, envPtr, clsCfg, pFieldVer, pSigInt);
        if (emu.call(fnGetIntField, envPtr, obj, fidInstVer) !== 123) {
            throw new Error("GetIntField expected 123");
        }
        emu.call(fnSetIntField, envPtr, obj, fidInstVer, 456);
        if (emu.jni.getField(obj, "VERSION") !== 456) {
            throw new Error("SetIntField / getField roundtrip expected 456");
        }
    "#;

    JsRunner::run_source_with_args(script, &[]).expect("static fields and [C char[] test failed");
}

#[test]
fn js_v015_feedback_fixes() {
    let script = r#"
        const emu = Emu.create({ packageName: "com.test.v015", hleAccel: true });
        emu.diag.enable();

        // 1. getStaticField / getField 未设置时返回 null（非 undefined）
        if (emu.jni.getStaticField("com/foo/Bar", "NOPE") !== null) {
            throw new Error("expected null for unset static field");
        }
        const instObj = emu.jni.newObject("com/foo/Bar");
        if (emu.jni.getField(instObj, "NOPE") !== null) {
            throw new Error("expected null for unset instance field");
        }

        // 2. hook.attach 到未映射地址必须抛明确错误，不再静默失效
        let attachThrew = false;
        try {
            emu.hook.attach(0x12340000, { onEnter() {} });
        } catch (e) {
            attachThrew = String(e).includes("未映射") || String(e).includes("0x12340000");
        }
        if (!attachThrew) {
            throw new Error("expected hook.attach on unmapped address to throw");
        }

        // 3. emu.hook.importReplace("lrand48", ...) 按符号名直接替换导入函数
        let lrandHits = 0;
        const hImp = emu.hook.importReplace("lrand48", () => {
            lrandHits++;
            return 0x1337;
        });
        // 通过未实现符号 + getauxval(999) + GetStaticObjectField 触发 EnvDiag 三个新维度
        const unimplAddr = __native.hookImportResolve(0, "fake_missing_sym");
        emu.call(unimplAddr);
        emu.call(unimplAddr); // 二次命中应只打印一次 WARN，但 diag 计数为 2
        const auxvAddr = __native.hookImportResolve(0, "getauxval");
        emu.call(auxvAddr, 999);
        const lrandAddr = __native.hookImportResolve(0, "lrand48");
        const r = emu.call(lrandAddr);
        if (r !== 0x1337 || lrandHits !== 1) {
            throw new Error(`hook.importReplace failed: r=${r}, hits=${lrandHits}`);
        }
        hImp.detach();

        // 触发 GetStaticObjectField 返回 NULL -> 记录 missingJniFields
        const envPtr = emu.jni.envPtr;
        const vtable = Number(emu.mem.readU64(envPtr));
        const fnFindClass = Number(emu.mem.readU64(vtable + 6 * 8));
        const fnGetStaticFieldID = Number(emu.mem.readU64(vtable + 144 * 8));
        const fnGetStaticObjectField = Number(emu.mem.readU64(vtable + 145 * 8));
        const fnRegisterNatives = Number(emu.mem.readU64(vtable + 215 * 8));
        const sBuf = emu.mem.alloc(256);
        const ws = (off, s) => { emu.mem.writeCString(sBuf + off, s); return sBuf + off; };
        const cls = emu.call(fnFindClass, envPtr, ws(0, "com/foo/Bar"));
        const fid = emu.call(fnGetStaticFieldID, envPtr, cls, ws(32, "missingField"), ws(64, "[C"));
        emu.call(fnGetStaticObjectField, envPtr, cls, fid);

        const rep = emu.diag.report();
        if (rep.missingHle["fake_missing_sym"] !== 2) {
            throw new Error("missingHle mismatch: " + JSON.stringify(rep.missingHle));
        }
        if (rep.missingAuxv["999"] !== 1) {
            throw new Error("missingAuxv mismatch: " + JSON.stringify(rep.missingAuxv));
        }
        if (!rep.missingJniFields["com/foo/Bar.missingField([C)"]) {
            throw new Error("missingJniFields mismatch: " + JSON.stringify(rep.missingJniFields));
        }

        // 4. callNative(..., { this: instObj }) 与 callNativeOn(instObj, ...) 传递真实 this
        // 在 r-xp cpu_init 页尾部写一个简单 native 函数：mov x0, x1; ret（直接返回收到的 X1/this）
        const fnEchoThis = 0xdead1200;
        emu.mem.writeU32(fnEchoThis, 0xAA0103E0); // mov x0, x1
        emu.mem.writeU32(fnEchoThis + 4, 0xD65F03C0); // ret
        const regStruct = emu.mem.alloc(24);
        emu.mem.writeU64(regStruct, BigInt(ws(96, "echoThis")));
        emu.mem.writeU64(regStruct + 8, BigInt(ws(120, "()J")));
        emu.mem.writeU64(regStruct + 16, BigInt(fnEchoThis));
        emu.call(fnRegisterNatives, envPtr, cls, regStruct, 1);

        const got1 = emu.jni.callNative("com/foo/Bar", "echoThis", [], { this: instObj });
        const got2 = emu.jni.callNativeOn(instObj, "com/foo/Bar", "echoThis", []);
        const gotStatic = emu.jni.callNative("com/foo/Bar", "echoThis", []);
        if (got1 !== instObj || got2 !== instObj) {
            throw new Error(`callNative with this failed: got1=${got1}, got2=${got2}, expected=${instObj}`);
        }
        if (gotStatic !== cls) {
            throw new Error(`callNative static expected cls=${cls}, got=${gotStatic}`);
        }
    "#;

    JsRunner::run_source_with_args(script, &[]).expect("v0.1.5 feedback fixes test failed");
}

#[test]
fn js_jni_describe_field_method_and_object() {
    let script = r#"
        const emu = Emu.create({ packageName: "com.test.introspect", hleAccel: true });
        const envPtr = emu.jni.envPtr;
        const vtable = Number(emu.mem.readU64(envPtr));
        const fnFindClass = Number(emu.mem.readU64(vtable + 6 * 8));
        const fnGetMethodID = Number(emu.mem.readU64(vtable + 33 * 8));
        const fnGetFieldID = Number(emu.mem.readU64(vtable + 94 * 8));
        const fnGetObjectField = Number(emu.mem.readU64(vtable + 95 * 8));
        const fnGetStaticFieldID = Number(emu.mem.readU64(vtable + 144 * 8));

        const buf = emu.mem.alloc(256);
        const ws = (off, s) => { emu.mem.writeCString(buf + off, s); return buf + off; };

        const clsG0 = emu.call(fnFindClass, envPtr, ws(0, "cas/g0"));
        const clsJ0 = emu.call(fnFindClass, envPtr, ws(16, "cas/j0"));

        // 同名不同类字段：cas/g0.j[I 与 cas/j0.jLjava/lang/String;
        const fidG0J = emu.call(fnGetFieldID, envPtr, clsG0, ws(32, "j"), ws(40, "[I"));
        const fidJ0J = emu.call(fnGetFieldID, envPtr, clsJ0, ws(32, "j"), ws(48, "Ljava/lang/String;"));
        const fidStaticA = emu.call(fnGetStaticFieldID, envPtr, clsG0, ws(80, "a"), ws(88, "[C"));
        const midH = emu.call(fnGetMethodID, envPtr, clsG0, ws(96, "h"), ws(104, "()Ljava/lang/String;"));

        // 1. describeField 精确区分所属类
        const f1 = emu.jni.describeField(fidG0J);
        const f2 = emu.jni.describeField(fidJ0J);
        const f3 = emu.jni.describeField(fidStaticA);
        if (!f1 || f1.className !== "cas/g0" || f1.name !== "j" || f1.sig !== "[I" || f1.isStatic !== false) {
            throw new Error("describeField fidG0J mismatch: " + JSON.stringify(f1));
        }
        if (!f2 || f2.className !== "cas/j0" || f2.name !== "j" || f2.sig !== "Ljava/lang/String;" || f2.isStatic !== false) {
            throw new Error("describeField fidJ0J mismatch: " + JSON.stringify(f2));
        }
        if (!f3 || f3.className !== "cas/g0" || f3.name !== "a" || f3.isStatic !== true) {
            throw new Error("describeField fidStaticA mismatch: " + JSON.stringify(f3));
        }
        if (emu.jni.describeField(0x999999) !== null) {
            throw new Error("unknown fieldId should return null");
        }
        if (emu.jni.listFields().length < 3) {
            throw new Error("listFields expected >= 3");
        }

        // 2. describeMethod & listMethods
        const m1 = emu.jni.describeMethod(midH);
        if (!m1 || m1.className !== "cas/g0" || m1.name !== "h" || m1.sig !== "()Ljava/lang/String;" || m1.isStatic !== false) {
            throw new Error("describeMethod mismatch: " + JSON.stringify(m1));
        }
        if (emu.jni.describeMethod(0x999999) !== null) {
            throw new Error("unknown methodId should return null");
        }
        if (emu.jni.listMethods().length < 1) {
            throw new Error("listMethods expected >= 1");
        }

        // 3. describeObject 支持 jclass / custom / string / array
        const objJ0 = emu.jni.newObject("cas/j0");
        const strRef = emu.jni.newString("hello");
        emu.jni.setField(objJ0, "j", strRef);
        const dCls = emu.jni.describeObject(clsG0);
        const dObj = emu.jni.describeObject(objJ0);
        const dStr = emu.jni.describeObject(strRef);
        if (!dCls || dCls.className !== "cas/g0" || dCls.kind !== "class") {
            throw new Error("describeObject class mismatch: " + JSON.stringify(dCls));
        }
        if (!dObj || dObj.className !== "cas/j0" || dObj.kind !== "custom") {
            throw new Error("describeObject custom mismatch: " + JSON.stringify(dObj));
        }
        if (!dStr || dStr.kind !== "string") {
            throw new Error("describeObject string mismatch: " + JSON.stringify(dStr));
        }
        if (emu.jni.describeObject(0) !== null) {
            throw new Error("describeObject(0) should return null");
        }

        // 4. 在 GetObjectField (slot 95) Hook 回调内重入调用 describeField + describeObject
        let seenField = null;
        let seenObj = null;
        const h = emu.hook.attach(fnGetObjectField, {
            onEnter(ctx) {
                seenObj = emu.jni.describeObject(ctx.x1);
                seenField = emu.jni.describeField(ctx.x2);
            },
        });
        const gotRef = emu.call(fnGetObjectField, envPtr, objJ0, fidJ0J);
        h.detach();
        if (gotRef !== strRef) throw new Error("GetObjectField returned wrong ref");
        if (!seenField || seenField.className !== "cas/j0" || seenField.name !== "j") {
            throw new Error("reentrant describeField failed: " + JSON.stringify(seenField));
        }
        if (!seenObj || seenObj.className !== "cas/j0") {
            throw new Error("reentrant describeObject failed: " + JSON.stringify(seenObj));
        }
    "#;

    JsRunner::run_source_with_args(script, &[])
        .expect("JNI describeField/Method/Object test failed");
}

#[test]
fn js_jni_trace_events_and_subscription() {
    let script = r#"
        const emu = Emu.create({ packageName: "com.test.jnitrace", hleAccel: true });
        const envPtr = emu.jni.envPtr;
        const vtable = Number(emu.mem.readU64(envPtr));
        const fnFindClass = Number(emu.mem.readU64(vtable + 6 * 8));
        const fnGetMethodID = Number(emu.mem.readU64(vtable + 33 * 8));
        const fnCallObjectMethod = Number(emu.mem.readU64(vtable + 34 * 8));
        const fnGetFieldID = Number(emu.mem.readU64(vtable + 94 * 8));
        const fnGetObjectField = Number(emu.mem.readU64(vtable + 95 * 8));

        const buf = emu.mem.alloc(256);
        const ws = (off, s) => { emu.mem.writeCString(buf + off, s); return buf + off; };

        // 默认关闭，零记录
        const clsW0 = emu.call(fnFindClass, envPtr, ws(0, "cas/w0"));
        if (emu.jni.trace.events().length !== 0) {
            throw new Error("jni.trace should be disabled by default");
        }

        // 开启采集 + 实时订阅（无需硬编码虚表/槽位）
        const live = [];
        emu.jni.trace.start({ maxStrLen: 12 });
        emu.jni.trace.onEvent((ev) => live.push(ev));

        const fidF = emu.call(fnGetFieldID, envPtr, clsW0, ws(16, "f"), ws(24, "Lcas/p1;"));
        const objW0 = emu.jni.newObject("cas/w0");
        emu.call(fnGetObjectField, envPtr, objW0, fidF); // -> NULL

        // 连续 36 次 CallObjectMethod（超过 32 条 breadcrumb 上限，验证全量不截断 + 参数摘要截断）
        emu.jni.hook("java/lang/StringBuilder", {
            append(str) { return "appended:" + str; },
        });
        const clsSb = emu.call(fnFindClass, envPtr, ws(48, "java/lang/StringBuilder"));
        const midAppend = emu.call(fnGetMethodID, envPtr, clsSb, ws(80, "append"), ws(96, "(Ljava/lang/String;)Ljava/lang/String;"));
        const sbObj = emu.jni.newObject("java/lang/StringBuilder");
        const longStr = emu.jni.newString("hello_castle_token_payload_12345");
        for (let i = 0; i < 36; i++) {
            emu.call(fnCallObjectMethod, envPtr, sbObj, midAppend, longStr);
        }

        const events = emu.jni.trace.events();
        if (events.length !== live.length || events.length < 40) {
            throw new Error(`expected >=40 events without 32-entry truncation, got events=${events.length}, live=${live.length}`);
        }

        const nullEv = events.find((e) => e.op === "GetObjectField" && e.isNull);
        if (!nullEv || nullEv.className !== "cas/w0" || nullEv.member !== "f" || nullEv.sig !== "Lcas/p1;" || nullEv.ret !== "NULL") {
            throw new Error("unexpected GetObjectField NULL event: " + JSON.stringify(nullEv));
        }

        const callEv = events.find((e) => e.op === "CallObjectMethod" && e.member === "append");
        if (!callEv || !callEv.args[0] || !callEv.args[0].includes("hello_castle") || !callEv.ret.includes("appended:")) {
            throw new Error("unexpected CallObjectMethod event: " + JSON.stringify(callEv));
        }

        // 取消订阅 & 停止
        const countBeforeStop = events.length;
        emu.jni.trace.onEvent(null);
        emu.jni.trace.stop();
        emu.call(fnGetObjectField, envPtr, objW0, fidF);
        if (emu.jni.trace.events().length !== countBeforeStop) {
            throw new Error("jni.trace.stop did not stop recording");
        }
    "#;

    JsRunner::run_source_with_args(script, &[]).expect("JNI trace & subscription test failed");
}

#[test]
fn js_jni_hook_interface_dispatch_and_per_instance_this() {
    let script = r#"
        const emu = Emu.create({ packageName: "com.test.lazy", hleAccel: true });
        const envPtr = emu.jni.envPtr;
        const vtable = Number(emu.mem.readU64(envPtr));
        const fnFindClass = Number(emu.mem.readU64(vtable + 6 * 8));
        const fnGetMethodID = Number(emu.mem.readU64(vtable + 33 * 8));
        const fnCallObjectMethod = Number(emu.mem.readU64(vtable + 34 * 8));

        const buf = emu.mem.alloc(256);
        const ws = (off, s) => { emu.mem.writeCString(buf + off, s); return buf + off; };

        // 模拟 kotlin/Lazy.getValue() 被 3 个不同具体类实例调用（SynchronizedLazyImpl）
        const lazy1 = emu.jni.newObject("kotlin/SynchronizedLazyImpl");
        const lazy2 = emu.jni.newObject("kotlin/SynchronizedLazyImpl");
        const lazy3 = emu.jni.newObject("kotlin/SafePublicationLazyImpl");
        const targetA = emu.jni.newObject("cas/a0");
        const targetB = emu.jni.newObject("cas/b0");
        const targetW = emu.jni.newObject("cas/w0");

        const lazyMap = new Map([
            [lazy1, targetA],
            [lazy2, targetB],
            [lazy3, targetW],
        ]);

        // 仅在接口 "kotlin/Lazy" 上挂 Hook，必须对子类实例也生效，且能拿到真实 this 与 describeObject(self)
        const seenClasses = [];
        emu.jni.hook("kotlin/Lazy", {
            getValue(self) {
                if (this.ref !== self) {
                    throw new Error(`this.ref (${this.ref}) !== self (${self})`);
                }
                const desc = emu.jni.describeObject(self);
                if (!desc) throw new Error("describeObject(self) failed inside JNI hook");
                seenClasses.push(desc.className);
                return lazyMap.get(self) ?? null;
            },
        });

        const clsLazy = emu.call(fnFindClass, envPtr, ws(0, "kotlin/Lazy"));
        const midGetVal = emu.call(fnGetMethodID, envPtr, clsLazy, ws(32, "getValue"), ws(48, "()Ljava/lang/Object;"));

        const r1 = emu.call(fnCallObjectMethod, envPtr, lazy1, midGetVal);
        const r2 = emu.call(fnCallObjectMethod, envPtr, lazy2, midGetVal);
        const r3 = emu.call(fnCallObjectMethod, envPtr, lazy3, midGetVal);
        if (r1 !== targetA || r2 !== targetB || r3 !== targetW) {
            throw new Error(`per-instance Lazy dispatch failed: r1=${r1}, r2=${r2}, r3=${r3}`);
        }
        if (seenClasses.length !== 3 || seenClasses[0] !== "kotlin/SynchronizedLazyImpl" || seenClasses[2] !== "kotlin/SafePublicationLazyImpl") {
            throw new Error("unexpected seenClasses: " + JSON.stringify(seenClasses));
        }

        // 同时验证含对象实参的调用：回调第 1 参为 self，第 2 参为对象实参引用，且可 describeObject(arg)
        let seenArgClass = null;
        emu.jni.hook("java/lang/StringBuilder", {
            append(self, argRef) {
                const d = emu.jni.describeObject(argRef);
                seenArgClass = d ? d.className : null;
                return self;
            },
        });
        const clsSb = emu.call(fnFindClass, envPtr, ws(80, "java/lang/StringBuilder"));
        const midAppendObj = emu.call(fnGetMethodID, envPtr, clsSb, ws(112, "append"), ws(128, "(Ljava/lang/Object;)Ljava/lang/StringBuilder;"));
        const sb = emu.jni.newObject("java/lang/StringBuilder");
        const sbRet = emu.call(fnCallObjectMethod, envPtr, sb, midAppendObj, targetW);
        if (sbRet !== sb || seenArgClass !== "cas/w0") {
            throw new Error(`object arg hook failed: sbRet=${sbRet}, seenArgClass=${seenArgClass}`);
        }
    "#;

    JsRunner::run_source_with_args(script, &[])
        .expect("JNI interface hook & per-instance this dispatch test failed");
}

#[test]
fn js_jni_hook_field_vs_method_and_overload_isolation() {
    let script = r#"
        const emu = Emu.create({ packageName: "com.test.hookiso", hleAccel: true });
        const envPtr = emu.jni.envPtr;
        const vtable = Number(emu.mem.readU64(envPtr));
        const fnFindClass = Number(emu.mem.readU64(vtable + 6 * 8));
        const fnGetMethodID = Number(emu.mem.readU64(vtable + 33 * 8));
        const fnCallObjectMethod = Number(emu.mem.readU64(vtable + 34 * 8));
        const fnGetFieldID = Number(emu.mem.readU64(vtable + 94 * 8));
        const fnGetObjectField = Number(emu.mem.readU64(vtable + 95 * 8));

        const buf = emu.mem.alloc(256);
        const ws = (off, s) => { emu.mem.writeCString(buf + off, s); return buf + off; };

        const c0Obj = emu.jni.newObject("cas/c0");
        const g0Obj = emu.jni.newObject("cas/g0");
        const a1Obj = emu.jni.newObject("cas/a1");

        // 1. 同类 cas/g0 上同时注册同名字段 g、无参方法 g()Lcas/c0;、重载方法 g(I)Ljava/lang/String;
        emu.jni.hookField("cas/g0", {
            g() { return "field-g-val"; },
        });
        emu.jni.hookMethod("cas/g0", {
            "g()Lcas/c0;"() { return c0Obj; },
            "g(I)Ljava/lang/String;"(self, n) { return "overload-int:" + n; },
        });

        // 2. cas/a1 只注册字段 a，绝不能劫持同名方法 a()
        emu.jni.hookField("cas/a1", {
            "a:Ljava/lang/String;"() { return "only-field-a"; },
        });

        const clsG0 = emu.call(fnFindClass, envPtr, ws(0, "cas/g0"));
        const clsA1 = emu.call(fnFindClass, envPtr, ws(16, "cas/a1"));
        const fidG0G = emu.call(fnGetFieldID, envPtr, clsG0, ws(32, "g"), ws(40, "Ljava/lang/String;"));
        const midG0G0 = emu.call(fnGetMethodID, envPtr, clsG0, ws(32, "g"), ws(64, "()Lcas/c0;"));
        const midG0G1 = emu.call(fnGetMethodID, envPtr, clsG0, ws(32, "g"), ws(80, "(I)Ljava/lang/String;"));
        const fidA1A = emu.call(fnGetFieldID, envPtr, clsA1, ws(112, "a"), ws(40, "Ljava/lang/String;"));
        const midA1A = emu.call(fnGetMethodID, envPtr, clsA1, ws(112, "a"), ws(120, "()Ljava/lang/String;"));

        const gotFieldG = emu.call(fnGetObjectField, envPtr, g0Obj, fidG0G);
        if (emu.jni.getString(gotFieldG) !== "field-g-val") {
            throw new Error("field g hijacked or wrong: " + emu.jni.getString(gotFieldG));
        }
        const gotMethodG0 = emu.call(fnCallObjectMethod, envPtr, g0Obj, midG0G0);
        if (gotMethodG0 !== c0Obj) {
            throw new Error(`method g() expected c0Obj=${c0Obj}, got ${gotMethodG0}`);
        }
        const gotMethodG1 = emu.call(fnCallObjectMethod, envPtr, g0Obj, midG0G1, 7);
        if (emu.jni.getString(gotMethodG1) !== "overload-int:7") {
            throw new Error("overload g(I) wrong: " + emu.jni.getString(gotMethodG1));
        }

        const gotA1Field = emu.call(fnGetObjectField, envPtr, a1Obj, fidA1A);
        if (emu.jni.getString(gotA1Field) !== "only-field-a") {
            throw new Error("cas/a1.a field hook failed");
        }
        const gotA1Method = emu.call(fnCallObjectMethod, envPtr, a1Obj, midA1A);
        if (gotA1Method !== 0) {
            throw new Error("cas/a1.a() method should NOT be hijacked by field hook, got " + gotA1Method);
        }

        // 3. listHooks() 枚举已注册类别与签名
        const hooks = emu.jni.listHooks();
        if (hooks.length !== 4) {
            throw new Error("expected 4 hooks, got " + JSON.stringify(hooks));
        }
        const hasFieldG = hooks.some((h) => h.kind === "field" && h.className === "cas/g0" && h.name === "g");
        const hasMethodG0 = hooks.some((h) => h.kind === "method" && h.className === "cas/g0" && h.name === "g" && h.sig === "()Lcas/c0;");
        if (!hasFieldG || !hasMethodG0) {
            throw new Error("listHooks missing expected entries: " + JSON.stringify(hooks));
        }
    "#;

    JsRunner::run_source_with_args(script, &[])
        .expect("JNI hook field/method/overload isolation test failed");
}

#[test]
fn js_builtin_jdk_and_android_models() {
    let script = r#"
        const emu = Emu.create({ packageName: "com.test.jdkmodels", hleAccel: true });
        const envPtr = emu.jni.envPtr;
        const vtable = Number(emu.mem.readU64(envPtr));
        const slot = (n) => Number(emu.mem.readU64(vtable + n * 8));
        const fnFindClass = slot(6);
        const fnNewObject = slot(28);
        const fnGetMethodID = slot(33);
        const fnCallObj = slot(34);
        const fnCallBool = slot(37);
        const fnCallChar = slot(43);
        const fnCallInt = slot(49);
        const fnCallLong = slot(52);
        const fnGetStaticMid = slot(113);
        const fnCallStaticObj = slot(114);
        const fnCallStaticLong = slot(132);

        const buf = emu.mem.alloc(512);
        let cur = 0;
        const ws = (s) => { const p = buf + cur; emu.mem.writeCString(p, s); cur += s.length + 1; return p; };

        // 1. StringBuilder + String.toCharArray + charAt + substring
        const clsSb = emu.call(fnFindClass, envPtr, ws("java/lang/StringBuilder"));
        const midSbInit = emu.call(fnGetMethodID, envPtr, clsSb, ws("<init>"), ws("(Ljava/lang/String;)V"));
        const midSbAppS = emu.call(fnGetMethodID, envPtr, clsSb, ws("append"), ws("(Ljava/lang/String;)Ljava/lang/StringBuilder;"));
        const midSbAppI = emu.call(fnGetMethodID, envPtr, clsSb, ws("append"), ws("(I)Ljava/lang/StringBuilder;"));
        const midSbToStr = emu.call(fnGetMethodID, envPtr, clsSb, ws("toString"), ws("()Ljava/lang/String;"));

        const sb = emu.call(fnNewObject, envPtr, clsSb, midSbInit, emu.jni.newString("hi"));
        emu.call(fnCallObj, envPtr, sb, midSbAppS, emu.jni.newString("_"));
        emu.call(fnCallObj, envPtr, sb, midSbAppI, 42);
        const builtStr = emu.call(fnCallObj, envPtr, sb, midSbToStr);
        if (emu.jni.getString(builtStr) !== "hi_42") {
            throw new Error("StringBuilder failed: " + emu.jni.getString(builtStr));
        }

        const clsStr = emu.call(fnFindClass, envPtr, ws("java/lang/String"));
        const midToChars = emu.call(fnGetMethodID, envPtr, clsStr, ws("toCharArray"), ws("()[C"));
        const midCharAt = emu.call(fnGetMethodID, envPtr, clsStr, ws("charAt"), ws("(I)C"));
        const midSub = emu.call(fnGetMethodID, envPtr, clsStr, ws("substring"), ws("(II)Ljava/lang/String;"));
        const charsRef = emu.call(fnCallObj, envPtr, builtStr, midToChars);
        const chars = emu.jni.getChars(charsRef);
        if (!chars || chars.length !== 5 || chars[0] !== 0x68 || chars[4] !== 0x32) {
            throw new Error("String.toCharArray failed");
        }
        if (emu.call(fnCallChar, envPtr, builtStr, midCharAt, 3) !== 0x34) {
            throw new Error("String.charAt(3) expected '4'");
        }
        const subRef = emu.call(fnCallObj, envPtr, builtStr, midSub, 0, 2);
        if (emu.jni.getString(subRef) !== "hi") {
            throw new Error("String.substring(0,2) expected 'hi'");
        }

        // 2. ArrayList + Iterator
        const clsList = emu.call(fnFindClass, envPtr, ws("java/util/ArrayList"));
        const midListInit = emu.call(fnGetMethodID, envPtr, clsList, ws("<init>"), ws("()V"));
        const midListAdd = emu.call(fnGetMethodID, envPtr, clsList, ws("add"), ws("(Ljava/lang/Object;)Z"));
        const midListSize = emu.call(fnGetMethodID, envPtr, clsList, ws("size"), ws("()I"));
        const midListIter = emu.call(fnGetMethodID, envPtr, clsList, ws("iterator"), ws("()Ljava/util/Iterator;"));
        const list = emu.call(fnNewObject, envPtr, clsList, midListInit);
        emu.call(fnCallBool, envPtr, list, midListAdd, emu.jni.newString("one"));
        emu.call(fnCallBool, envPtr, list, midListAdd, emu.jni.newString("two"));
        if (emu.call(fnCallInt, envPtr, list, midListSize) !== 2) {
            throw new Error("ArrayList.size expected 2");
        }
        const clsIter = emu.call(fnFindClass, envPtr, ws("java/util/Iterator"));
        const midHasNext = emu.call(fnGetMethodID, envPtr, clsIter, ws("hasNext"), ws("()Z"));
        const midNext = emu.call(fnGetMethodID, envPtr, clsIter, ws("next"), ws("()Ljava/lang/Object;"));
        const it = emu.call(fnCallObj, envPtr, list, midListIter);
        const collected = [];
        while (emu.call(fnCallBool, envPtr, it, midHasNext)) {
            collected.push(emu.jni.getString(emu.call(fnCallObj, envPtr, it, midNext)));
        }
        if (collected.join(",") !== "one,two") {
            throw new Error("Iterator mismatch: " + collected.join(","));
        }

        // 3. HashMap
        const clsMap = emu.call(fnFindClass, envPtr, ws("java/util/HashMap"));
        const midMapInit = emu.call(fnGetMethodID, envPtr, clsMap, ws("<init>"), ws("()V"));
        const midMapPut = emu.call(fnGetMethodID, envPtr, clsMap, ws("put"), ws("(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;"));
        const midMapGet = emu.call(fnGetMethodID, envPtr, clsMap, ws("get"), ws("(Ljava/lang/Object;)Ljava/lang/Object;"));
        const map = emu.call(fnNewObject, envPtr, clsMap, midMapInit);
        emu.call(fnCallObj, envPtr, map, midMapPut, emu.jni.newString("k"), emu.jni.newString("v"));
        const gotV = emu.call(fnCallObj, envPtr, map, midMapGet, emu.jni.newString("k"));
        if (emu.jni.getString(gotV) !== "v") {
            throw new Error("HashMap.get mismatch");
        }

        // 4. Date + Random + System + Base64 + Settings$Secure
        const clsDate = emu.call(fnFindClass, envPtr, ws("java/util/Date"));
        const midDateInit = emu.call(fnGetMethodID, envPtr, clsDate, ws("<init>"), ws("()V"));
        const midGetTime = emu.call(fnGetMethodID, envPtr, clsDate, ws("getTime"), ws("()J"));
        const dateObj = emu.call(fnNewObject, envPtr, clsDate, midDateInit);
        const dateMs = emu.call(fnCallLong, envPtr, dateObj, midGetTime);
        if (dateMs < 1700000000000) {
            throw new Error("Date.getTime mismatch: " + dateMs);
        }

        const clsSys = emu.call(fnFindClass, envPtr, ws("java/lang/System"));
        const midCurMs = emu.call(fnGetStaticMid, envPtr, clsSys, ws("currentTimeMillis"), ws("()J"));
        const midGetProp = emu.call(fnGetStaticMid, envPtr, clsSys, ws("getProperty"), ws("(Ljava/lang/String;)Ljava/lang/String;"));
        const sysMs = emu.call(fnCallStaticLong, envPtr, clsSys, midCurMs);
        if (sysMs < dateMs) {
            throw new Error("System.currentTimeMillis mismatch: " + sysMs + " < " + dateMs);
        }
        const archRef = emu.call(fnCallStaticObj, envPtr, clsSys, midGetProp, emu.jni.newString("os.arch"));
        if (emu.jni.getString(archRef) !== "aarch64") {
            throw new Error("System.getProperty(os.arch) mismatch");
        }

        const clsB64 = emu.call(fnFindClass, envPtr, ws("android/util/Base64"));
        const midB64Enc = emu.call(fnGetStaticMid, envPtr, clsB64, ws("encodeToString"), ws("([BI)Ljava/lang/String;"));
        const midB64Dec = emu.call(fnGetStaticMid, envPtr, clsB64, ws("decode"), ws("(Ljava/lang/String;I)[B"));
        const rawBytes = emu.jni.newByteArray(new Uint8Array([0x41, 0x42, 0x43]));
        const b64StrRef = emu.call(fnCallStaticObj, envPtr, clsB64, midB64Enc, rawBytes, 2); // NO_WRAP
        if (emu.jni.getString(b64StrRef) !== "QUJD") {
            throw new Error("Base64.encodeToString mismatch: " + emu.jni.getString(b64StrRef));
        }
        const decRef = emu.call(fnCallStaticObj, envPtr, clsB64, midB64Dec, b64StrRef, 0);
        if (hex(emu.jni.getBytes(decRef)) !== "414243") {
            throw new Error("Base64.decode mismatch");
        }

        const clsSec = emu.call(fnFindClass, envPtr, ws("android/provider/Settings$Secure"));
        const midSecGet = emu.call(fnGetStaticMid, envPtr, clsSec, ws("getString"), ws("(Landroid/content/ContentResolver;Ljava/lang/String;)Ljava/lang/String;"));
        const aidRef = emu.call(fnCallStaticObj, envPtr, clsSec, midSecGet, 0, emu.jni.newString("android_id"));
        if (emu.jni.getString(aidRef) !== "9774d56d682e549c") {
            throw new Error("Settings$Secure android_id mismatch");
        }

        // 5. Kotlin 标准库：Lazy (内置 value 字段免 Hook)、Pair、EmptyList.INSTANCE、CollectionsKt.joinToString
        const clsLazy = emu.call(fnFindClass, envPtr, ws("kotlin/Lazy"));
        const midLazyGet = emu.call(fnGetMethodID, envPtr, clsLazy, ws("getValue"), ws("()Ljava/lang/Object;"));
        const midLazyInit = emu.call(fnGetMethodID, envPtr, clsLazy, ws("isInitialized"), ws("()Z"));
        const lazyHolder = emu.jni.newObject("kotlin/SynchronizedLazyImpl");
        const w0 = emu.jni.newObject("cas/w0");
        emu.jni.setField(lazyHolder, "value", w0);
        if (!emu.call(fnCallBool, envPtr, lazyHolder, midLazyInit)) {
            throw new Error("Lazy.isInitialized expected true");
        }
        if (emu.call(fnCallObj, envPtr, lazyHolder, midLazyGet) !== w0) {
            throw new Error("built-in Lazy.getValue should return fields.value");
        }

        const clsPair = emu.call(fnFindClass, envPtr, ws("kotlin/Pair"));
        const midPairInit = emu.call(fnGetMethodID, envPtr, clsPair, ws("<init>"), ws("(Ljava/lang/Object;Ljava/lang/Object;)V"));
        const midFirst = emu.call(fnGetMethodID, envPtr, clsPair, ws("getFirst"), ws("()Ljava/lang/Object;"));
        const pair = emu.call(fnNewObject, envPtr, clsPair, midPairInit, emu.jni.newString("lhs"), emu.jni.newString("rhs"));
        if (emu.jni.getString(emu.call(fnCallObj, envPtr, pair, midFirst)) !== "lhs") {
            throw new Error("kotlin/Pair.getFirst mismatch");
        }

        const clsColKt = emu.call(fnFindClass, envPtr, ws("kotlin/collections/CollectionsKt"));
        const midJoin = emu.call(fnGetStaticMid, envPtr, clsColKt, ws("joinToString"), ws("(Ljava/lang/Iterable;Ljava/lang/CharSequence;Ljava/lang/CharSequence;Ljava/lang/CharSequence;)Ljava/lang/String;"));
        const joinedRef = emu.call(fnCallStaticObj, envPtr, clsColKt, midJoin, list, emu.jni.newString("|"), emu.jni.newString("["), emu.jni.newString("]"));
        if (emu.jni.getString(joinedRef) !== "[one|two]") {
            throw new Error("CollectionsKt.joinToString mismatch: " + emu.jni.getString(joinedRef));
        }

        const fnGetStaticFid = slot(144);
        const fnGetStaticObj = slot(145);
        const clsEmptyList = emu.call(fnFindClass, envPtr, ws("kotlin/collections/EmptyList"));
        const fidInst = emu.call(fnGetStaticFid, envPtr, clsEmptyList, ws("INSTANCE"), ws("Lkotlin/collections/EmptyList;"));
        const emptyInst = emu.call(fnGetStaticObj, envPtr, clsEmptyList, fidInst);
        if (!emptyInst || emu.call(fnCallInt, envPtr, emptyInst, midListSize) !== 0) {
            throw new Error("EmptyList.INSTANCE mismatch");
        }

        // 6. 用户 emu.jni.hook 优先级高于内置模型
        emu.jni.hookMethod("java/util/Date", { getTime() { return 1234567890; } });
        if (emu.call(fnCallLong, envPtr, dateObj, midGetTime) !== 1234567890) {
            throw new Error("user hook should override built-in Date.getTime");
        }
    "#;

    JsRunner::run_source_with_args(script, &[]).expect("built-in JDK/Android models test failed");
}

#[test]
fn js_disasm_static_and_mem() {
    let script = r#"
        // 1. Emu.disasm with Uint8Array (default pc = 0 and custom pc / BigInt / hex string)
        const bytes = Emu.asm("mov x0, #0x42; add x0, x0, #1; ret", 0x40001000);
        const d0 = Emu.disasm(bytes);
        if (d0.length !== 3) throw new Error("expected 3 insns, got " + d0.length);
        if (d0[0].addr !== 0 || d0[0].addrHex !== "0x0000000000000000") {
            throw new Error("unexpected default pc: " + JSON.stringify(d0[0]));
        }
        if (!d0[0].word.startsWith("0x") || d0[0].word.length !== 10) {
            throw new Error("unexpected word format: " + d0[0].word);
        }
        if (!d0[0].asm.toLowerCase().includes("mov") || !d0[2].asm.toLowerCase().includes("ret")) {
            throw new Error("unexpected disasm mnemonics: " + JSON.stringify(d0));
        }

        const dPc = Emu.disasm(bytes, 0x40001000n);
        if (dPc[0].addr !== 0x40001000 || dPc[0].addrHex !== "0x0000000040001000") {
            throw new Error("unexpected custom pc[0]: " + JSON.stringify(dPc[0]));
        }
        if (dPc[1].addr !== 0x40001004 || dPc[2].addrHex !== "0x0000000040001008") {
            throw new Error("unexpected custom pc step: " + JSON.stringify(dPc));
        }
        // Subarray with non-zero byteOffset must only disassemble the slice
        const dSub = Emu.disasm(bytes.subarray(4, 12), 0x40001004);
        if (dSub.length !== 2 || dSub[0].asm !== dPc[1].asm || dSub[1].asm !== dPc[2].asm) {
            throw new Error("subarray disasm mismatch: " + JSON.stringify(dSub));
        }

        // 2. Emu.disasm with hex string (whitespace + undecodable .word fallback + trailing partial bytes)
        const hexWithWs = hex(bytes).replace(/(..)/g, "$1 ").trim() + "\n ff ff ff ff aa";
        const dHex = Emu.disasm(hexWithWs, "0x1000");
        if (dHex.length !== 4) {
            throw new Error("expected 4 full words (ignoring trailing 1 byte), got " + dHex.length);
        }
        if (dHex[0].asm !== d0[0].asm || dHex[2].asm !== d0[2].asm) {
            throw new Error("hex disasm mismatch with Uint8Array disasm");
        }
        if (dHex[3].word !== "0xffffffff" || dHex[3].asm !== ".word 0xffffffff" || dHex[3].addr !== 0x100c) {
            throw new Error("fallback .word mismatch: " + JSON.stringify(dHex[3]));
        }

        // Validation errors on bad hex / bad input type
        for (const bad of ["abc", "zzzz", 12345, null]) {
            let threw = false;
            try {
                Emu.disasm(bad);
            } catch (_) {
                threw = true;
            }
            if (!threw) throw new Error("expected Emu.disasm to throw for " + String(bad));
        }

        // 3. emu.mem.disasm(addr, count?) + clamping (1..=256) + reentrant ctx.mem.disasm
        const emu = Emu.create({ packageName: "com.test.disasm", hleAccel: true });
        const codeBase = 0xdead1100;
        const nWritten = emu.mem.patchAsm(codeBase, "mov x0, #0x42; add x0, x0, #1; ret");
        if (nWritten !== 12) throw new Error("unexpected patchAsm bytes: " + nWritten);
        emu.mem.writeU32(codeBase + 12, 0xffffffff);

        const memDefault = emu.mem.disasm(codeBase);
        if (memDefault.length !== 16) {
            throw new Error("expected default count 16, got " + memDefault.length);
        }
        if (memDefault[0].addr !== codeBase || !memDefault[0].asm.toLowerCase().includes("mov")) {
            throw new Error("unexpected mem.disasm[0]: " + JSON.stringify(memDefault[0]));
        }
        if (memDefault[3].asm !== ".word 0xffffffff") {
            throw new Error("unexpected mem.disasm[3]: " + JSON.stringify(memDefault[3]));
        }

        // Clamp lower bound (0 -> 1) and upper bound (500 -> 256)
        const memMin = emu.mem.disasm(codeBase, 0);
        if (memMin.length !== 1) throw new Error("expected clamp min=1, got " + memMin.length);
        const bigBuf = emu.mem.alloc(2048);
        const memMax = emu.mem.disasm(bigBuf, 500);
        if (memMax.length !== 256) throw new Error("expected clamp max=256, got " + memMax.length);

        // Reentrant ctx.mem.disasm inside hook.code
        let hookDisasm = null;
        const hk = emu.hook.code(codeBase, (ctx, pc) => {
            hookDisasm = ctx.mem.disasm(pc, 2);
        }, { once: true });
        const rv = emu.call(codeBase);
        hk.detach();
        if (rv !== 0x43) throw new Error("expected 0x43, got " + rv);
        if (!hookDisasm || hookDisasm.length !== 2 || hookDisasm[0].addr !== codeBase) {
            throw new Error("reentrant ctx.mem.disasm failed: " + JSON.stringify(hookDisasm));
        }

        let badCountThrew = false;
        try {
            emu.mem.disasm(codeBase, 1.5);
        } catch (_) {
            badCountThrew = true;
        }
        if (!badCountThrew) throw new Error("expected mem.disasm to reject non-integer count");
    "#;

    JsRunner::run_source_with_args(script, &[]).expect("JS disasm API test failed");
}

#[test]
fn js_trace_dump_search_calltree_and_crypto_scan() {
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir().join(format!("runidbg_js_trace_parity_{pid}"));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let idx_path = tmp_dir.join("parity.idx");
    let rtrace_path = tmp_dir.join("parity.rtrace");

    let script = r##"
        const idxPath = args[0];
        const rtracePath = args[1];

        const emu = Emu.create({ packageName: "com.test.traceparity", hleAccel: true });
        const codeBase = 0xdead1100;
        const calleeAddr = codeBase + 0x100;

        // Heap buffers for ASCII search, byte-pattern search, and crypto input/output detection
        const asciiBuf = emu.mem.alloc(64);
        const binBuf = emu.mem.alloc(64);
        const cryptoIn = emu.mem.alloc(64);
        const cryptoOut = emu.mem.alloc(64);
        emu.mem.writeBytes(cryptoIn, new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]));

        // Callee: execute several instructions so calltree sees a real child frame
        emu.mem.patchAsm(calleeAddr, [
            "mov x9, #1",
            "add x9, x9, #2",
            "add x9, x9, #3",
            "add x9, x9, #4",
            "mov x0, x9",
            "ret",
        ].join("\n"));

        // Entry(x0=asciiBuf, x1=binBuf, x2=cryptoIn, x3=cryptoOut):
        //  1) save lr/fp, call callee via BL
        //  2) load 0x1337 into x10 (for searchVal)
        //  3) store "RUNIDBG!" (8B) into [x0] (for searchAscii)
        //  4) store 0xefbeadde (LE bytes: de ad be ef) into [x1] (for searchBytes)
        //  5) read [x2], load MD5 IV constants into w11..w14, store result into [x3] (for cryptoScan)
        //  6) restore lr/fp and return
        emu.mem.patchAsm(codeBase, [
            "stp x29, x30, [sp, #-16]!",
            "mov x19, x0",
            "mov x20, x1",
            "mov x21, x2",
            "mov x22, x3",
            "bl #0xec",
            "mov x10, #0x1337",
            // "RUNIDBG!" LE u64: 'R'(52) 'U'(55) 'N'(4e) 'I'(49) 'D'(44) 'B'(42) 'G'(47) '!'(21)
            "movz x11, #0x5552",
            "movk x11, #0x494e, lsl #16",
            "movk x11, #0x4244, lsl #32",
            "movk x11, #0x2147, lsl #48",
            "str x11, [x19]",
            // 0xefbeadde LE -> bytes de ad be ef
            "movz w12, #0xadde",
            "movk w12, #0xefbe, lsl #16",
            "str w12, [x20]",
            // Crypto window: read input, materialize MD5 IV constants, write output
            "ldr x15, [x21]",
            "movz w11, #0x2301",
            "movk w11, #0x6745, lsl #16",
            "movz w12, #0xab89",
            "movk w12, #0xefcd, lsl #16",
            "movz w13, #0xdcfe",
            "movk w13, #0x98ba, lsl #16",
            "movz w14, #0x5476",
            "movk w14, #0x1032, lsl #16",
            "eor w11, w11, w15",
            "str w11, [x22]",
            "str w12, [x22, #4]",
            "ldp x29, x30, [sp], #16",
            "mov x0, x10",
            "ret",
        ].join("\n"));

        emu.trace.start({
            output: idxPath,
            level: "full",
            start: codeBase,
            end: codeBase + 0x200,
            capacity: 4096,
        });
        const ret = emu.call(codeBase, asciiBuf, binBuf, cryptoIn, cryptoOut);
        const stats = emu.trace.stop();
        if (ret !== 0x1337) throw new Error("unexpected entry retval: " + ret);
        if (stats.records < 20 || stats.extRecords < 4) {
            throw new Error("unexpected trace stats: " + JSON.stringify(stats));
        }

        const tr = Trace.open(idxPath);
        if (tr.missingExtWarning) throw new Error("expected ext file to be present");

        // --- 1. tr.dump ---
        const dAll = tr.dump();
        if (dAll.totalRecords !== stats.records || dAll.totalExtRecords !== stats.extRecords) {
            throw new Error("dump totals mismatch: " + JSON.stringify(dAll));
        }
        if (dAll.missingExtWarning !== false || dAll.returned !== dAll.lines.length) {
            throw new Error("dump metadata mismatch");
        }
        if (dAll.simdDeltas !== undefined || dAll.nzcv !== undefined) {
            throw new Error("expected no simdDeltas/nzcv when traceSimd is off");
        }
        const dOpts = tr.dump({ skip: 1, limit: 8, base: codeBase, showOpcode: true });
        if (dOpts.returned < 8) throw new Error("expected >= 8 lines from dump");
        if (!dOpts.lines[0].startsWith("#000001 [+0x4]")) {
            throw new Error("dump skip/base line mismatch: " + dOpts.lines[0]);
        }
        // showOpcode adds raw 8-hex opcode in brackets/column
        const dNoOp = tr.dump({ skip: 1, limit: 1, base: codeBase, showOpcode: false });
        if (dOpts.lines[0] === dNoOp.lines[0]) {
            throw new Error("expected showOpcode: true to alter formatted line");
        }
        const joinedAll = dAll.lines.join("\n");
        if (!joinedAll.includes("[MEM ")) {
            throw new Error("expected full trace dump to include [MEM ...] lines:\n" + joinedAll);
        }

        // --- 2. tr.searchVal ---
        const sv = tr.searchVal(0x1337, { base: codeBase, showOpcode: true });
        if (sv.totalRecords !== stats.records || sv.returned < 1 || sv.lines.length !== sv.returned) {
            throw new Error("searchVal(0x1337) failed: " + JSON.stringify(sv));
        }
        if (!sv.lines[0].includes("0x0000000000001337") || !sv.lines[0].includes("[+0x")) {
            throw new Error("unexpected searchVal line: " + sv.lines[0]);
        }
        const svPaged = tr.searchVal("0x1337", { skip: 0, limit: 1 });
        if (svPaged.returned !== 1) throw new Error("searchVal limit=1 failed");

        // --- 3. tr.searchAscii ---
        const sa = tr.searchAscii("RUNIDBG!", { base: codeBase });
        if (sa.returned < 1 || sa.lines.length !== sa.returned || sa.hits.length !== sa.returned) {
            throw new Error("searchAscii failed: " + JSON.stringify(sa));
        }
        const ah = sa.hits[0];
        if (
            ah.addr !== asciiBuf ||
            ah.len !== 8 ||
            !ah.pcHex.startsWith("0x") ||
            !ah.addrHex.startsWith("0x") ||
            typeof ah.seq !== "number" ||
            typeof ah.pc !== "number" ||
            !ah.location ||
            !ah.location.startsWith("+0x")
        ) {
            throw new Error("unexpected searchAscii hit shape: " + JSON.stringify(ah));
        }
        if (!sa.lines[0].includes('("RUNIDBG!")')) {
            throw new Error("unexpected searchAscii line: " + sa.lines[0]);
        }
        const saZero = tr.searchAscii("RUNIDBG!", { limit: 0 });
        if (saZero.returned !== 0 || saZero.hits.length !== 0 || saZero.lines.length !== 0) {
            throw new Error("searchAscii limit=0 should return empty: " + JSON.stringify(saZero));
        }
        const saNoBase = tr.searchAscii("RUNIDBG!");
        if (saNoBase.returned < 1 || saNoBase.hits[0].location !== null) {
            throw new Error("searchAscii without base should have null location: " + JSON.stringify(saNoBase.hits[0]));
        }

        // --- 4. tr.searchBytes (hex string with whitespace, Uint8Array, subarray, and error) ---
        const sbHex = tr.searchBytes("de ad be ef", { base: codeBase });
        const sbArr = tr.searchBytes(new Uint8Array([0xde, 0xad, 0xbe, 0xef]), { base: codeBase });
        const padded = new Uint8Array([0x00, 0xde, 0xad, 0xbe, 0xef, 0x00]);
        const sbSub = tr.searchBytes(padded.subarray(1, 5), { base: codeBase });
        if (sbHex.returned < 1 || sbArr.returned !== sbHex.returned || sbSub.returned !== sbHex.returned) {
            throw new Error("searchBytes hex vs Uint8Array/subarray mismatch: " + JSON.stringify({ sbHex, sbArr, sbSub }));
        }
        let badPatThrew = false;
        try {
            tr.searchBytes("zz");
        } catch (_) {
            badPatThrew = true;
        }
        if (!badPatThrew) throw new Error("expected searchBytes to reject invalid hex");
        const bh = sbHex.hits[0];
        if (
            bh.addr !== binBuf ||
            bh.len !== 4 ||
            bh.addrHex !== sbArr.hits[0].addrHex ||
            !bh.location ||
            !bh.location.startsWith("+0x")
        ) {
            throw new Error("unexpected searchBytes hit: " + JSON.stringify(bh));
        }

        // --- 5. tr.calltree ---
        const ct = tr.calltree({ base: codeBase, maxDepth: 4, minInsns: 1, limit: 50 });
        if (ct.totalRecords !== stats.records || ct.totalNodes < 2 || ct.returned < 2) {
            throw new Error("unexpected calltree summary: " + JSON.stringify(ct));
        }
        const root = ct.nodes[0];
        const child = ct.nodes.find((n) => n.depth === 1 && n.targetPc === calleeAddr);
        if (
            root.depth !== 0 ||
            root.callerOffset !== null ||
            root.targetOffset !== "+0x0" ||
            root.insnCount !== stats.records
        ) {
            throw new Error("unexpected calltree root: " + JSON.stringify(root));
        }
        if (
            !child ||
            child.targetHex !== "0x00000000dead1200" ||
            child.targetOffset !== "+0x100" ||
            !child.callerOffset ||
            !child.callerOffset.startsWith("+0x") ||
            child.insnCount < 5 ||
            child.percent <= 0
        ) {
            throw new Error("unexpected calltree child: " + JSON.stringify(child));
        }
        const ctDepth0 = tr.calltree({ maxDepth: 0, minInsns: 1 });
        if (ctDepth0.returned !== 1 || ctDepth0.nodes[0].depth !== 0) {
            throw new Error("calltree maxDepth=0 filter failed: " + JSON.stringify(ctDepth0));
        }
        // Default minInsns = 1000 keeps root (depth 0) while filtering small children
        const ctDefault = tr.calltree();
        if (ctDefault.returned !== 1 || ctDefault.nodes[0].depth !== 0 || ctDefault.totalNodes < 2) {
            throw new Error("calltree default minInsns=1000 failed: " + JSON.stringify(ctDefault));
        }

        // --- 6. tr.cryptoScan ---
        const cs = tr.cryptoScan({ base: codeBase });
        if (
            cs.totalRecords !== stats.records ||
            cs.totalExtRecords !== stats.extRecords ||
            cs.missingExtWarning !== false ||
            cs.hitGroupCount < 1 ||
            cs.groups.length !== cs.hitGroupCount
        ) {
            throw new Error("unexpected cryptoScan summary: " + JSON.stringify(cs));
        }
        const md5 = cs.groups.find((g) => g.algorithm === "MD5");
        if (!md5) {
            throw new Error("expected MD5 crypto hit group, got: " + JSON.stringify(cs.groups));
        }
        if (
            md5.hitCount < 4 ||
            !md5.firstPcHex.startsWith("0x") ||
            !md5.firstPcOffset ||
            !md5.firstPcOffset.startsWith("+0x") ||
            !md5.distinctConstants.includes("0x67452301") ||
            !md5.distinctConstants.includes("0xefcdab89") ||
            !Array.isArray(md5.inputAddrs) ||
            !Array.isArray(md5.outputAddrs) ||
            md5.inputAddrs.length < 1 ||
            md5.outputAddrs.length < 1 ||
            !md5.inputAddrs[0].addrHex.startsWith("0x") ||
            typeof md5.inputAddrs[0].len !== "number"
        ) {
            throw new Error("unexpected MD5 group shape: " + JSON.stringify(md5));
        }

        tr.close();
        let closedThrew = false;
        try {
            tr.dump();
        } catch (_) {
            closedThrew = true;
        }
        if (!closedThrew) throw new Error("expected closed TraceReaderHandle.dump() to throw");

        // --- 7. Verify .rtrace archive inherits baseAddr automatically ---
        Trace.pack(idxPath, rtracePath, { baseAddr: codeBase });
        const trArch = Trace.open(rtracePath);
        const archDump = trArch.dump({ limit: 2 });
        if (!archDump.lines[0].includes("[+0x0]")) {
            throw new Error("expected .rtrace dump to inherit baseAddr: " + archDump.lines[0]);
        }
        const archCt = trArch.calltree({ minInsns: 1 });
        if (archCt.nodes[0].targetOffset !== "+0x0") {
            throw new Error("expected .rtrace calltree to inherit baseAddr: " + JSON.stringify(archCt.nodes[0]));
        }
        const archCs = trArch.cryptoScan();
        const archMd5 = archCs.groups.find((g) => g.algorithm === "MD5");
        if (!archMd5 || !archMd5.firstPcOffset || !archMd5.firstPcOffset.startsWith("+0x")) {
            throw new Error("expected .rtrace cryptoScan to inherit baseAddr: " + JSON.stringify(archMd5));
        }
        trArch.close();

        // --- 8. Verify tr.dump() attaches simdDeltas and nzcv when traceSimd is enabled ---
        const simdIdxPath = idxPath + ".simd.idx";
        const simdCode = codeBase + 0x200;
        // ldr q0, [x0] (0x3DC00000); subs x0, x0, x0 (0xEB000000); ret (0xD65F03C0)
        emu.mem.writeU32(simdCode, 0x3DC00000);
        emu.mem.writeU32(simdCode + 4, 0xEB000000);
        emu.mem.writeU32(simdCode + 8, 0xD65F03C0);
        const simdBuf = emu.mem.alloc(16);
        emu.mem.writeBytes(simdBuf, new Uint8Array([1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]));
        emu.trace.start({
            output: simdIdxPath,
            level: "full",
            traceSimd: true,
            start: simdCode,
            end: simdCode + 0x20,
            capacity: 256,
        });
        emu.call(simdCode, simdBuf);
        emu.trace.stop();
        const trSimd = Trace.open(simdIdxPath);
        const simdDump = trSimd.dump({ limit: 16 });
        if (!Array.isArray(simdDump.simdDeltas) || simdDump.simdDeltas.length < 1) {
            throw new Error("expected dump.simdDeltas when traceSimd: true: " + JSON.stringify(simdDump));
        }
        if (simdDump.simdDeltas[0].reg !== "q0" || !simdDump.simdDeltas[0].valueHex.startsWith("0x")) {
            throw new Error("unexpected dump.simdDeltas[0]: " + JSON.stringify(simdDump.simdDeltas[0]));
        }
        if (!Array.isArray(simdDump.nzcv) || simdDump.nzcv.length < 1 || !simdDump.nzcv[0].flags.includes("Z")) {
            throw new Error("unexpected dump.nzcv: " + JSON.stringify(simdDump.nzcv));
        }
        trSimd.close();
    "##;

    JsRunner::run_source_with_args(
        script,
        &[
            idx_path.to_string_lossy().to_string(),
            rtrace_path.to_string_lossy().to_string(),
        ],
    )
    .expect("JS trace dump/search/calltree/cryptoScan test failed");

    // Verify new TypeScript declarations are present in RUNIDBG_DTS
    let dts_path = write_type_definitions(&tmp_dir).unwrap();
    let dts = std::fs::read_to_string(&dts_path).unwrap();
    for needle in [
        "interface DisasmInstruction",
        "function disasm(",
        "disasm(addr:",
        "interface TraceDumpOptions",
        "interface TraceDumpResult",
        "interface TraceSearchBytesResult",
        "interface TraceCalltreeResult",
        "interface TraceCryptoScanResult",
        "searchVal(",
        "searchAscii(",
        "searchBytes(",
        "calltree(",
        "cryptoScan(",
    ] {
        assert!(
            dts.contains(needle),
            "runidbg.d.ts missing expected declaration: {needle}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
