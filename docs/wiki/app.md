# Work with recordings in the app

After [setup](getting-started/installation.md), open **PyMicroglia extras**. Start with a completed measurement folder. A raw image alone has no cell identities to follow.

## Load recordings

Enter your folder in **Saved measurement run**. On the desktop you can use **Browse folders**. Check the number of measured cells in the status line. **Review saved files** opens the outputs.

To compare recordings, open **Set conditions**, then **Load recordings together**. Enter one measurement folder per line and choose **Add recordings**. Switch between them using **Recording**.

## Follow a cell

Choose **Follow a cell**, select a **Cell** and press **Play**. Drag the frame slider to inspect an apparent change in the cell outline. Changing **Rate** alters playback speed only.

## Estimate a rhythm

Choose **+ Add analysis**. Select **Measurements**, **Method** and **Detrending**. In **Advanced**, set the shortest and longest period in hours and check the significance test. Choose **Run this recording**. Select the completed run and **Show this result in plots**. A period estimate alone does not establish rhythmicity.

## Adjust and export a plot

Choose **Edit plot** to change **Label size**, **Line width**, **Data colour** or the vertical limits. **Undo appearance** restores the previous display. Choose **Export figure**, then **Configure export**. Review the saved output in **Results and export**. Changing the axis range leaves measured values unchanged.

## Example to inspect

![Tracked with synthetic data](plots/images/tracked.webp){ loading=lazy }

**Tracked.** Check whether a track stays on the same cell across frames. [See the example and settings](plots/image-checks.md).
