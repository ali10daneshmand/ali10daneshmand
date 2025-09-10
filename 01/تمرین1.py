import geopandas as gpd
import matplotlib.pyplot as plt

file_path = "C:\\Users\\Lenovo\\Desktop\\10\\مباحث\\تمرین\\01\\ne_110m_admin_0_countries.shp"
world = gpd.read_file(file_path)

world.loc[world['NAME'] == 'Iran', 'color'] = 'red'
world['color'] = world['color'].fillna('lightgray')

world.plot(column='color', legend=True, figsize=(10, 6))

plt.title('World Map with Iran Highlighted')
plt.axis('off')
plt.show()