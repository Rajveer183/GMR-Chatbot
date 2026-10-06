import React, { useMemo, useState } from "react";
import {
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  useReactTable,
  type ColumnDef,
  type SortingFn,
  type SortingState,
} from "@tanstack/react-table";
import { ArrowDown, ArrowUp, ArrowUpDown } from "lucide-react";
import type { AITableSpec } from "../api/client";
import { formatTableCell, numericValueOf } from "../utils/formatters";

type TableRow = Record<string, unknown>;

/**
 * Cells arrive as strings the backend already formatted ("1,234.00"), so the
 * default lexicographic comparator would order them wrongly -- "9" after "10".
 * This compares the underlying numbers when both cells are numeric and falls
 * back to a natural string compare otherwise. It only changes row *order*; the
 * displayed text is always the backend's.
 */
const numericAwareSort: SortingFn<TableRow> = (rowA, rowB, columnId) => {
  const rawA = rowA.getValue(columnId);
  const rawB = rowB.getValue(columnId);
  const numA = numericValueOf(rawA);
  const numB = numericValueOf(rawB);

  if (numA !== null && numB !== null) return numA - numB;
  if (numA !== null) return -1;
  if (numB !== null) return 1;
  return String(rawA ?? "").localeCompare(String(rawB ?? ""), undefined, {
    numeric: true,
    sensitivity: "base",
  });
};

interface ResultTableProps {
  table: AITableSpec;
}

export const ResultTable: React.FC<ResultTableProps> = ({ table }) => {
  const [sorting, setSorting] = useState<SortingState>([]);

  const columns = useMemo<ColumnDef<TableRow>[]>(
    () =>
      table.columns.map((name) => ({
        id: name,
        // accessorFn, not accessorKey: these ids are human header labels that
        // can contain dots and spaces, which accessorKey would parse as a deep
        // property path and fail to resolve.
        accessorFn: (row: TableRow) => row[name],
        header: name.replace(/_/g, " ").toUpperCase(),
        cell: (info) => formatTableCell(info.getValue()),
        sortingFn: numericAwareSort,
      })),
    [table.columns]
  );

  const data = useMemo<TableRow[]>(() => table.rows ?? [], [table.rows]);

  const instance = useReactTable({
    data,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });

  const rows = instance.getRowModel().rows;

  return (
    <div className="table-card">
      <div className="table-card-toolbar">
        <div>
          <h3 className="table-card-title">{table.title}</h3>
          <p className="table-card-subtitle">
            Total rows: {table.total_rows.toLocaleString()}
          </p>
        </div>
      </div>
      <div className="table-container">
        <table className="data-table">
          <thead>
            {instance.getHeaderGroups().map((group) => (
              <tr key={group.id}>
                {group.headers.map((header) => {
                  const sorted = header.column.getIsSorted();
                  return (
                    <th key={header.id}>
                      <button
                        type="button"
                        className="th-sort-btn"
                        onClick={header.column.getToggleSortingHandler()}
                        title="Sort by this column"
                      >
                        <span>{flexRender(header.column.columnDef.header, header.getContext())}</span>
                        {sorted === "asc" ? (
                          <ArrowUp size={12} />
                        ) : sorted === "desc" ? (
                          <ArrowDown size={12} />
                        ) : (
                          <ArrowUpDown size={12} className="th-sort-idle" />
                        )}
                      </button>
                    </th>
                  );
                })}
              </tr>
            ))}
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.id}>
                {row.getVisibleCells().map((cell) => (
                  <td key={cell.id}>
                    {flexRender(cell.column.columnDef.cell, cell.getContext())}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};
