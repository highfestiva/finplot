#!/usr/bin/env python3

import finplot as fplt
import json
import pandas as pd


# download 15 Lighter BTC order books, one per minute (free sample from 0xArchive, no API key)
url = 'https://0xarchive.io/samples/evaluation/data/lighter/btc/l2_checkpoints.parquet'
df = pd.read_parquet(url).set_index('timestamp')

# extract volume heatmap as a TIME x PRICE matrix, 20 dollars per step
step = 20
low = df['mid_price'].mean()//step*step - 600
high = low + 1200
books = []
for bids,asks in zip(df['bids'], df['asks']):
    ob = pd.DataFrame(json.loads(bids)+json.loads(asks), columns=['price','volume'])
    ob = ob[(ob['price']>=low) & (ob['price']<high)]
    books.append(ob.groupby(ob['price']//step*step)['volume'].sum())
prices = range(int(high)-step, int(low)-step, -step)
df_volume_heatmap = pd.DataFrame(books, index=df.index).reindex(columns=prices).fillna(0)

# plot
colmap = fplt.ColorMap([0.0, 0.5, 1.0], [[225,235,250], [90,140,220], [10,30,110]])
fplt.create_plot('Lighter BTC 1m orderbook heatmap')
fplt.plot(df['mid_price'], color='#f60', width=3, legend='Mid price')
fplt.heatmap(df_volume_heatmap, rect_size=1, colmap=colmap, colcurve=lambda x: x*x)
fplt.set_y_range(low, high)
fplt.show()
