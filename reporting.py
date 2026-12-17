from openpyxl import Workbook
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill

FONT_NAME = "Arial"
HEADER_FONT = Font(name=FONT_NAME, bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", start_color="305496")
BODY_FONT = Font(name=FONT_NAME)

EPOCH_COLUMNS = [
    ("Epoch", "epoch", "0"),
    ("Learning rate", "lr", "0.0E+00"),
    ("Train loss", "train_loss", "0.0000"),
    ("Train accuracy", "train_acc", "0.00%"),
    ("Validation loss", "val_loss", "0.0000"),
    ("Validation accuracy", "val_acc", "0.00%"),
    ("Duration (s)", "duration", "0.0"),
]

BATCH_COLUMNS = [
    ("Epoch", "epoch", "0"),
    ("Batch", "batch", "0"),
    ("Global step", "step", "0"),
    ("Loss", "loss", "0.0000"),
    ("Accuracy", "acc", "0.00%"),
]


def _write_table(sheet, columns, records):
    for col_idx, (title, _, _) in enumerate(columns, start=1):
        cell = sheet.cell(row=1, column=col_idx, value=title)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        sheet.column_dimensions[cell.column_letter].width = 20

    for row_idx, record in enumerate(records, start=2):
        for col_idx, (_, key, number_format) in enumerate(columns, start=1):
            cell = sheet.cell(row=row_idx, column=col_idx, value=record.get(key))
            cell.font = BODY_FONT
            cell.number_format = number_format

    sheet.freeze_panes = "A2"


def _add_line_chart(sheet, anchor, title, x_title, y_title, x_col, y_cols,
                    n_rows, markers=True, label_skip=1):
    chart = LineChart()
    chart.title = title
    chart.title.overlay = False
    chart.x_axis.title = x_title
    chart.x_axis.title.overlay = False
    chart.y_axis.title = y_title
    chart.y_axis.title.overlay = False
    chart.x_axis.delete = False
    chart.y_axis.delete = False
    chart.roundedCorners = False
    chart.legend.overlay = False
    chart.legend.position = "b"
    chart.dispBlanksAs = "span"
    chart.height = 9
    chart.width = 18

    for col in y_cols:
        chart.add_data(
            Reference(sheet, min_col=col, min_row=1, max_row=n_rows + 1),
            titles_from_data=True,
        )
    chart.set_categories(Reference(sheet, min_col=x_col, min_row=2, max_row=n_rows + 1))

    chart.x_axis.tickLblSkip = label_skip
    chart.x_axis.tickMarkSkip = label_skip

    for series in chart.series:
        series.smooth = False
        if markers:
            series.marker.symbol = "circle"
            series.marker.size = 5
        else:
            series.marker.symbol = "none"
            series.graphicalProperties.line.width = 12000

    sheet.add_chart(chart, anchor)


def _write_summary(sheet, summary):
    sheet.title = "Summary"
    sheet.column_dimensions["A"].width = 34
    sheet.column_dimensions["B"].width = 48

    for col_idx, title in enumerate(("Parameter", "Value"), start=1):
        cell = sheet.cell(row=1, column=col_idx, value=title)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center")

    for row_idx, (key, value) in enumerate(summary, start=2):
        name_cell = sheet.cell(row=row_idx, column=1, value=key)
        value_cell = sheet.cell(row=row_idx, column=2, value=value)
        name_cell.font = Font(name=FONT_NAME, bold=True)
        value_cell.font = BODY_FONT
        value_cell.alignment = Alignment(horizontal="left")


def write_report(path, summary, epoch_records, batch_records):
    workbook = Workbook()

    _write_summary(workbook.active, summary)

    epoch_sheet = workbook.create_sheet("Epochs")
    _write_table(epoch_sheet, EPOCH_COLUMNS, epoch_records)
    n_epochs = len(epoch_records)
    if n_epochs:
        _add_line_chart(epoch_sheet, "I2", "Loss per epoch", "Epoch", "Loss",
                        x_col=1, y_cols=[3, 5], n_rows=n_epochs)
        _add_line_chart(epoch_sheet, "I21", "Accuracy per epoch", "Epoch", "Accuracy",
                        x_col=1, y_cols=[4, 6], n_rows=n_epochs)

    batch_sheet = workbook.create_sheet("Batches")
    _write_table(batch_sheet, BATCH_COLUMNS, batch_records)
    n_batches = len(batch_records)
    if n_batches:
        skip = max(1, n_batches // 10)
        _add_line_chart(batch_sheet, "H2", "Training loss per batch", "Global step", "Loss",
                        x_col=3, y_cols=[4], n_rows=n_batches, markers=False, label_skip=skip)
        _add_line_chart(batch_sheet, "H21", "Training accuracy per batch", "Global step", "Accuracy",
                        x_col=3, y_cols=[5], n_rows=n_batches, markers=False, label_skip=skip)

    workbook.save(path)
