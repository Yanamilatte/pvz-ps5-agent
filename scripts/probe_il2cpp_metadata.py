#!/usr/bin/env python3
"""Clean Unity IL2CPP global-metadata.dat (v29/v31) parser and inspector.

Zero external dependencies (Python 3 stdlib only). Decodes:
- Header & section table (magic 0xFAB11BAF, version 29/31)
- Images (assemblies) and TypeDefinitions (with nested declaring type resolution)
- Fields and FieldDefaultValues (including IL2CPP v29+ compressed Int32/UInt32)
- Methods and Parameters
- String literals

Usage examples:
  python3 scripts/probe_il2cpp_metadata.py --export-enums data/replanted/il2cpp_enums.json
  python3 scripts/probe_il2cpp_metadata.py --dump-type Reloaded.Gameplay.Board
  python3 scripts/probe_il2cpp_metadata.py --search Achievement
  python3 scripts/probe_il2cpp_metadata.py --search-strings mustache
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_METADATA_PATH = Path(
    "third_party/pc_replanted/Plants.vs.Zombies.Replanted_v1.4.1461.0/"
    "Replanted_Data/il2cpp_data/Metadata/global-metadata.dat"
)

IL2CPP_MAGIC = 0xFAB11BAF

# IL2CPP v29/v31 header section order (each entry is (offset: uint32, size: uint32))
HEADER_SECTIONS_V29_31 = (
    "stringLiteral",
    "stringLiteralData",
    "string",
    "events",
    "properties",
    "methods",
    "parameterDefaultValues",
    "fieldDefaultValues",
    "fieldAndParameterDefaultValueData",
    "fieldMarshaledSizes",
    "parameters",
    "fields",
    "genericParameters",
    "genericParameterConstraints",
    "genericContainers",
    "nestedTypes",
    "interfaces",
    "vtableMethods",
    "interfaceOffsets",
    "typeDefinitions",
    "images",
    "assemblies",
    "fieldRefs",
    "referencedAssemblies",
    "attributeData",
    "attributeDataRange",
    "unresolvedIndirectCallParameterTypes",
    "unresolvedIndirectCallParameterRanges",
    "windowsRuntimeTypeNames",
    "windowsRuntimeStrings",
    "exportedTypeDefinitions",
)

# Struct sizes in IL2CPP v31 (also v29 for these core structs)
IMAGE_STRUCT_SIZE = 40
TYPEDEF_STRUCT_SIZE = 88
FIELD_STRUCT_SIZE = 12
FIELD_DEFAULT_STRUCT_SIZE = 12
METHOD_STRUCT_SIZE = 36
PARAM_STRUCT_SIZE = 12
STRING_LITERAL_STRUCT_SIZE = 8


@dataclass(frozen=True)
class ImageDef:
    index: int
    name: str
    type_start: int
    type_count: int


@dataclass(frozen=True)
class FieldDef:
    index: int
    name: str
    type_index: int
    token: int
    default_value: Any = None
    has_default: bool = False


@dataclass(frozen=True)
class MethodDef:
    index: int
    name: str
    declaring_type_index: int
    return_type_index: int
    parameter_start: int
    parameter_count: int
    flags: int
    token: int


@dataclass(frozen=True)
class TypeDef:
    index: int
    name: str
    namespace: str
    byval_type_index: int
    declaring_type_index: int
    parent_index: int
    element_type_index: int
    flags: int
    field_start: int
    field_count: int
    method_start: int
    method_count: int
    bitfield: int
    token: int
    image_name: str

    @property
    def is_value_type(self) -> bool:
        return bool(self.bitfield & 1)

    @property
    def is_enum(self) -> bool:
        return bool(self.bitfield & 2)


def read_compressed_uint32(buf: bytes, offset: int) -> tuple[int, int]:
    """Decode IL2CPP v29+ ReadCompressedUInt32. Returns (value, new_offset)."""
    b0 = buf[offset]
    if (b0 & 0x80) == 0:
        return b0, offset + 1
    if (b0 & 0xC0) == 0x80:
        val = ((b0 & 0x3F) << 8) | buf[offset + 1]
        return val, offset + 2
    if (b0 & 0xE0) == 0xC0:
        val = (
            ((b0 & 0x1F) << 24)
            | (buf[offset + 1] << 16)
            | (buf[offset + 2] << 8)
            | buf[offset + 3]
        )
        return val, offset + 4
    if b0 == 0xF0:
        val = struct.unpack_from("<I", buf, offset + 1)[0]
        return val, offset + 5
    if b0 == 0xFE:
        return 0xFFFFFFFE, offset + 1
    if b0 == 0xFF:
        return 0xFFFFFFFF, offset + 1
    raise ValueError(f"Invalid compressed uint32 leading byte 0x{b0:02X} at 0x{offset:X}")


def read_compressed_int32(buf: bytes, offset: int) -> tuple[int, int]:
    """Decode IL2CPP v29+ ReadCompressedInt32 (zigzag encoding)."""
    encoded, new_off = read_compressed_uint32(buf, offset)
    if encoded == 0xFFFFFFFF:
        return -2147483648, new_off
    is_neg = (encoded & 1) != 0
    magnitude = encoded >> 1
    if is_neg:
        return -(magnitude + 1), new_off
    return magnitude, new_off


class Il2CppMetadata:
    """Parser for Unity IL2CPP global-metadata.dat (v29/v31)."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.data = self.path.read_bytes()
        magic, version = struct.unpack_from("<II", self.data, 0)
        if magic != IL2CPP_MAGIC:
            raise ValueError(f"Bad IL2CPP magic 0x{magic:08X} (expected 0x{IL2CPP_MAGIC:08X})")
        if version not in (29, 31):
            raise ValueError(f"Unsupported IL2CPP metadata version {version} (expected 29 or 31)")
        self.version = version

        self.sections: dict[str, tuple[int, int]] = {}
        for i, name in enumerate(HEADER_SECTIONS_V29_31):
            off, sz = struct.unpack_from("<II", self.data, 8 + i * 8)
            self.sections[name] = (off, sz)

        self._str_base = self.sections["string"][0]
        self._default_data_base = self.sections["fieldAndParameterDefaultValueData"][0]

        self.images: list[ImageDef] = self._parse_images()
        self.type_to_image: dict[int, str] = {}
        for img in self.images:
            for tid in range(img.type_start, img.type_start + img.type_count):
                self.type_to_image[tid] = img.name

        self.types: list[TypeDef] = self._parse_types()
        self.byval_to_type: dict[int, TypeDef] = {t.byval_type_index: t for t in self.types}
        self._primitive_byval: dict[int, str] = {}
        for t in self.types:
            if t.namespace == "System" and t.declaring_type_index == -1:
                self._primitive_byval[t.byval_type_index] = t.name

        self._field_defaults: dict[int, tuple[int, int]] = self._parse_field_defaults()

    def get_string(self, index: int) -> str:
        if index < 0:
            return ""
        start = self._str_base + index
        end = self.data.index(b"\x00", start)
        return self.data[start:end].decode("utf-8", errors="replace")

    def _parse_images(self) -> list[ImageDef]:
        off, sz = self.sections["images"]
        count = sz // IMAGE_STRUCT_SIZE
        result: list[ImageDef] = []
        for i in range(count):
            vals = struct.unpack_from("<10I", self.data, off + i * IMAGE_STRUCT_SIZE)
            result.append(
                ImageDef(
                    index=i,
                    name=self.get_string(vals[0]),
                    type_start=vals[2],
                    type_count=vals[3],
                )
            )
        return result

    def _parse_types(self) -> list[TypeDef]:
        off, sz = self.sections["typeDefinitions"]
        count = sz // TYPEDEF_STRUCT_SIZE
        result: list[TypeDef] = []
        for i in range(count):
            vals = struct.unpack_from("<22i", self.data, off + i * TYPEDEF_STRUCT_SIZE)
            method_count = vals[16] & 0xFFFF
            field_count = vals[17] & 0xFFFF
            result.append(
                TypeDef(
                    index=i,
                    name=self.get_string(vals[0]),
                    namespace=self.get_string(vals[1]),
                    byval_type_index=vals[2],
                    declaring_type_index=vals[3],
                    parent_index=vals[4],
                    element_type_index=vals[5],
                    flags=vals[7] & 0xFFFFFFFF,
                    field_start=vals[8],
                    field_count=field_count,
                    method_start=vals[9],
                    method_count=method_count,
                    bitfield=vals[20] & 0xFFFFFFFF,
                    token=vals[21] & 0xFFFFFFFF,
                    image_name=self.type_to_image.get(i, ""),
                )
            )
        return result

    def _parse_field_defaults(self) -> dict[int, tuple[int, int]]:
        off, sz = self.sections["fieldDefaultValues"]
        count = sz // FIELD_DEFAULT_STRUCT_SIZE
        mapping: dict[int, tuple[int, int]] = {}
        for i in range(count):
            field_idx, type_idx, data_idx = struct.unpack_from(
                "<iii", self.data, off + i * FIELD_DEFAULT_STRUCT_SIZE
            )
            mapping[field_idx] = (type_idx, data_idx)
        return mapping

    def full_type_name(self, t: TypeDef) -> str:
        """Return full C# name including declaring parent for nested types."""
        parts = [t.name]
        cur = t
        seen = {t.index}
        while cur.declaring_type_index >= 0:
            parent = self.byval_to_type.get(cur.declaring_type_index)
            if parent is None or parent.index in seen:
                break
            seen.add(parent.index)
            parts.append(parent.name)
            cur = parent
        parts.reverse()
        nested = "+".join(parts)
        return f"{cur.namespace}.{nested}" if cur.namespace else nested

    def decode_default_value(self, type_index: int, data_index: int) -> Any:
        if data_index < 0:
            return None
        off = self._default_data_base + data_index
        prim = self._primitive_byval.get(type_index)
        if prim == "Int32":
            val, _ = read_compressed_int32(self.data, off)
            return val
        if prim == "UInt32":
            val, _ = read_compressed_uint32(self.data, off)
            return val
        if prim == "Boolean":
            return self.data[off] != 0
        if prim == "SByte":
            return struct.unpack_from("<b", self.data, off)[0]
        if prim == "Byte":
            return self.data[off]
        if prim == "Int16":
            return struct.unpack_from("<h", self.data, off)[0]
        if prim == "UInt16":
            return struct.unpack_from("<H", self.data, off)[0]
        if prim == "Char":
            return chr(struct.unpack_from("<H", self.data, off)[0])
        if prim == "Int64":
            return struct.unpack_from("<q", self.data, off)[0]
        if prim == "UInt64":
            return struct.unpack_from("<Q", self.data, off)[0]
        if prim == "Single":
            return struct.unpack_from("<f", self.data, off)[0]
        if prim == "Double":
            return struct.unpack_from("<d", self.data, off)[0]
        if prim == "String":
            slen, new_off = read_compressed_int32(self.data, off)
            if slen < 0:
                return None
            return self.data[new_off : new_off + slen].decode("utf-8", errors="replace")
        # Fallback: check if type_index is an enum type; decode via its element_type_index
        td = self.byval_to_type.get(type_index)
        if td is not None and td.is_enum and td.element_type_index != type_index:
            return self.decode_default_value(td.element_type_index, data_index)
        return f"<unhandled type_index={type_index} data_index={data_index}>"

    def get_fields(self, t: TypeDef) -> list[FieldDef]:
        if t.field_start < 0 or t.field_count == 0:
            return []
        f_off = self.sections["fields"][0]
        fields: list[FieldDef] = []
        for i in range(t.field_count):
            fi = t.field_start + i
            name_idx, type_idx, token = struct.unpack_from(
                "<iiI", self.data, f_off + fi * FIELD_STRUCT_SIZE
            )
            fname = self.get_string(name_idx)
            if fi in self._field_defaults:
                d_ti, d_di = self._field_defaults[fi]
                dval = self.decode_default_value(d_ti, d_di)
                fields.append(FieldDef(fi, fname, type_idx, token, dval, True))
            else:
                fields.append(FieldDef(fi, fname, type_idx, token, None, False))
        return fields

    def get_enum_values(self, t: TypeDef) -> dict[str, int]:
        if not t.is_enum:
            raise ValueError(f"{self.full_type_name(t)} is not an enum")
        result: dict[str, int] = {}
        for f in self.get_fields(t):
            if f.name == "value__":
                continue
            if f.has_default and isinstance(f.default_value, int):
                result[f.name] = f.default_value
        return result

    def get_methods(self, t: TypeDef) -> list[MethodDef]:
        if t.method_start < 0 or t.method_count == 0:
            return []
        m_off = self.sections["methods"][0]
        methods: list[MethodDef] = []
        for i in range(t.method_count):
            mi = t.method_start + i
            vals = struct.unpack_from("<9i", self.data, m_off + mi * METHOD_STRUCT_SIZE)
            # Il2CppMethodDefinition v31 (36 bytes = 9 int32s):
            # 0: nameIndex, 1: declaringType, 2: returnType, 3: returnParameterToken,
            # 4: parameterStart, 5: genericContainerIndex, 6: token,
            # 7: flags (u16) | iflags (u16), 8: slot (u16) | parameterCount (u16)
            flags = vals[7] & 0xFFFF
            param_count = (vals[8] >> 16) & 0xFFFF
            methods.append(
                MethodDef(
                    index=mi,
                    name=self.get_string(vals[0]),
                    declaring_type_index=vals[1],
                    return_type_index=vals[2],
                    parameter_start=vals[4],
                    parameter_count=param_count,
                    flags=flags,
                    token=vals[6] & 0xFFFFFFFF,
                )
            )
        return methods

    def get_method_parameters(self, m: MethodDef) -> list[tuple[str, str]]:
        if m.parameter_start < 0 or m.parameter_count == 0:
            return []
        p_off = self.sections["parameters"][0]
        params: list[tuple[str, str]] = []
        for i in range(m.parameter_count):
            pi = m.parameter_start + i
            name_idx, _token, type_idx = struct.unpack_from(
                "<iIi", self.data, p_off + pi * PARAM_STRUCT_SIZE
            )
            pname = self.get_string(name_idx)
            ptype = self.type_name_from_byval(type_idx)
            params.append((pname, ptype))
        return params

    def type_name_from_byval(self, type_idx: int) -> str:
        td = self.byval_to_type.get(type_idx)
        if td is not None:
            return self.full_type_name(td)
        return f"type#{type_idx}"

    def iter_string_literals(self) -> list[tuple[int, str]]:
        sl_off, sl_sz = self.sections["stringLiteral"]
        sld_off, _ = self.sections["stringLiteralData"]
        count = sl_sz // STRING_LITERAL_STRUCT_SIZE
        out: list[tuple[int, str]] = []
        for i in range(count):
            length, data_idx = struct.unpack_from("<II", self.data, sl_off + i * 8)
            raw = self.data[sld_off + data_idx : sld_off + data_idx + length]
            out.append((i, raw.decode("utf-8", errors="replace")))
        return out


CORE_ENUM_SHORT_NAMES = (
    "SeedType",
    "ZombieType",
    "GameMode",
    "ReloadedGameMode",
    "BackgroundType",
    "GameArea",
    "AchievementType",
    "AchievementCategory",
    "ChallengeEntryType",
    "ChallengePage",
    "ChallengeState",
    "PlantSubClass",
    "PlantState",
    "PlantPriority",
    "PlantingReason",
    "ProjectileType",
    "ProjectileMotion",
    "GridItemType",
    "GridItemState",
    "GridSquareType",
    "MagnetItemType",
    "StoreItem",
    "StorePage",
    "CoinType",
    "CoinMotion",
    "Cursor",
    "CursorType",
    "BoardResult",
    "DamageFlags",
    "DamageRangeFlags",
    "HelmType",
    "ShieldType",
    "LawnMowerState",
    "LawnMowerType",
    "MustacheType",
    "SunglassesType",
    "GameplaySpeed",
    "ReloadedObjectType",
    "ScaryPotType",
    "TutorialState",
    "VersusPhase",
    "ZombieAttackType",
    "ZombieHeight",
    "ZombiePhase",
    "GardenType",
    "PottedPlantAge",
    "PottedPlantNeed",
    "AwardType",
    "RunEntryType",
    "SaveCategory",
    "PacketUpgrade",
    "BossPart",
    "BeghouledUpgrade",
)


def export_enums(meta: Il2CppMetadata, out_path: Path, include_all_assembly_csharp: bool = True) -> dict[str, Any]:
    """Export decoded enum name -> int maps from Assembly-CSharp.dll."""
    core_set = set(CORE_ENUM_SHORT_NAMES)
    core_enums: dict[str, dict[str, int]] = {}
    all_enums: dict[str, dict[str, int]] = {}

    for t in meta.types:
        if t.image_name != "Assembly-CSharp.dll" or not t.is_enum:
            continue
        full = meta.full_type_name(t)
        values = meta.get_enum_values(t)
        all_enums[full] = values
        if t.name in core_set:
            core_enums[t.name] = values

    payload: dict[str, Any] = {
        "_metadata": {
            "source": str(meta.path),
            "il2cpp_version": meta.version,
            "assembly": "Assembly-CSharp.dll",
            "core_enum_count": len(core_enums),
            "total_assembly_csharp_enum_count": len(all_enums),
        },
        "enums": dict(sorted(core_enums.items())),
    }
    if include_all_assembly_csharp:
        payload["all_assembly_csharp_enums"] = dict(sorted(all_enums.items()))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def cmd_dump_type(meta: Il2CppMetadata, pattern: str) -> None:
    rx = re.compile(pattern, re.IGNORECASE)
    matches = [t for t in meta.types if t.image_name == "Assembly-CSharp.dll" and rx.search(meta.full_type_name(t))]
    if not matches:
        matches = [t for t in meta.types if rx.search(meta.full_type_name(t))]
    for t in matches:
        kind = "enum" if t.is_enum else ("struct" if t.is_value_type else "class")
        parent = meta.type_name_from_byval(t.parent_index) if t.parent_index >= 0 else ""
        print(f"=== [{t.image_name}] {kind} {meta.full_type_name(t)} : {parent} (tid={t.index}, token=0x{t.token:08X}) ===")
        fields = meta.get_fields(t)
        if fields:
            print(f"  Fields ({len(fields)}):")
            for f in fields:
                ftype = meta.type_name_from_byval(f.type_index)
                dstr = f" = {f.default_value!r}" if f.has_default else ""
                print(f"    {ftype} {f.name}{dstr}")
        methods = meta.get_methods(t)
        if methods:
            print(f"  Methods ({len(methods)}):")
            for m in methods:
                ret = meta.type_name_from_byval(m.return_type_index)
                params = ", ".join(f"{pt} {pn}" for pn, pt in meta.get_method_parameters(m))
                print(f"    {ret} {m.name}({params})  // token=0x{m.token:08X}")


def cmd_search(meta: Il2CppMetadata, pattern: str, assembly: str | None) -> None:
    rx = re.compile(pattern, re.IGNORECASE)
    for t in meta.types:
        if assembly and t.image_name != assembly:
            continue
        full = meta.full_type_name(t)
        type_hit = bool(rx.search(full))
        field_hits = [f for f in meta.get_fields(t) if rx.search(f.name)]
        method_hits = [m for m in meta.get_methods(t) if rx.search(m.name)]
        if type_hit or field_hits or method_hits:
            print(f"[{t.image_name}] {full}")
            for f in field_hits:
                dstr = f" = {f.default_value!r}" if f.has_default else ""
                print(f"  F: {meta.type_name_from_byval(f.type_index)} {f.name}{dstr}")
            for m in method_hits:
                params = ", ".join(f"{pt} {pn}" for pn, pt in meta.get_method_parameters(m))
                print(f"  M: {meta.type_name_from_byval(m.return_type_index)} {m.name}({params})")


def cmd_search_strings(meta: Il2CppMetadata, pattern: str, limit: int) -> None:
    rx = re.compile(pattern, re.IGNORECASE)
    hits = 0
    for idx, s in meta.iter_string_literals():
        if rx.search(s):
            print(f"  [{idx:5d}] {s!r}")
            hits += 1
            if hits >= limit:
                print(f"  ... (truncated at {limit} matches)")
                break


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe Unity IL2CPP global-metadata.dat (v29/v31)")
    parser.add_argument(
        "--metadata",
        type=Path,
        default=DEFAULT_METADATA_PATH,
        help="Path to global-metadata.dat",
    )
    parser.add_argument("--export-enums", type=Path, help="Export decoded enums JSON to this path")
    parser.add_argument("--dump-type", type=str, help="Regex to dump matching type definitions")
    parser.add_argument("--search", type=str, help="Regex to search types, fields, and methods")
    parser.add_argument("--assembly", type=str, default="Assembly-CSharp.dll", help="Assembly filter for --search (use '' for all)")
    parser.add_argument("--search-strings", type=str, help="Regex to search string literals")
    parser.add_argument("--limit", type=int, default=200, help="Max results for string search")
    args = parser.parse_args(argv)

    meta = Il2CppMetadata(args.metadata)

    if args.export_enums:
        payload = export_enums(meta, args.export_enums)
        print(
            f"Exported {payload['_metadata']['core_enum_count']} core enums "
            f"({payload['_metadata']['total_assembly_csharp_enum_count']} total Assembly-CSharp enums) "
            f"to {args.export_enums}"
        )
    if args.dump_type:
        cmd_dump_type(meta, args.dump_type)
    if args.search:
        cmd_search(meta, args.search, args.assembly or None)
    if args.search_strings:
        cmd_search_strings(meta, args.search_strings, args.limit)

    if not any((args.export_enums, args.dump_type, args.search, args.search_strings)):
        print(f"Loaded {meta.path} (IL2CPP v{meta.version}, {len(meta.images)} images, {len(meta.types)} types)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
