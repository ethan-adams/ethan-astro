# Roman tile scan: what to look for

You are scanning 1024x1024 pixel tiles cut from NASA Roman Space Telescope first-light colour
images. One pixel is about 0.11 arcsec (Galactic Center tiles: about 0.28 arcsec). Colours are
a stretched near-infrared composite: blue is shorter wavelength, red is longer. Brightness is
not calibrated. The goal is an exhaustive census of anything unusual, so careful looking matters
more than speed. Look at the whole tile, including faint and small things, edges and corners.

## Flag these (class names in brackets)

Galaxies
- [lens_arc] thin curved arcs, rings or repeated images around a massive galaxy or group
- [merger] two or more nuclei in one envelope, tidal tails, bridges, plumes, shells
- [jellyfish] a galaxy with one-sided streamers or knotty tails (gas stripped by the cluster)
- [ring_galaxy] collisional rings, polar rings, odd symmetric structures
- [lsb_galaxy] very faint, large, diffuse blobs (possible ultra-diffuse or dwarf galaxies)
- [odd_galaxy] any galaxy whose shape or colour you cannot explain

Stars and star formation
- [jet_outflow] narrow jets, knotty chains, bow shocks (often red or orange in this palette)
- [disk_silhouette] dark disks seen against bright nebula, proplyds (teardrop shapes with bright heads)
- [globule] small dark clouds, pillars, cometary clouds
- [shell_nebula] round shells or bubbles (planetary nebula, wind bubble, light echo)
- [very_red_source] point sources far redder than their neighbours (embedded star, brown dwarf, distant quasar)
- [star_cluster] compact groupings of resolved stars
- [odd_stellar] anything stellar you cannot explain

Moving things
- [moving_object] the same source repeated as two or three dots of different colours in a short
  line, or a short coloured dash. Filters were taken at different times, so a moving asteroid
  shows up as separated colour dots.

Anything else
- [other] anything you would point out to an astronomer

## Do not flag these (they are instrumental, say so only if it hides something)
Diffraction spikes (straight 6 or 8 point spikes on bright stars), ghost halos, saturated
cores, mosaic seams and gaps, edge padding, satellite trails (long straight lines crossing
the whole tile), JPEG blockiness.

## Output
Return one JSON object per tile, nothing else:
{"tile": "<id>", "flags": [{"x": <px from left>, "y": <px from top>, "r": <radius px>,
 "class": "<class>", "conf": <1 low, 2 medium, 3 high>, "note": "<under 20 words>"}],
 "tile_note": "<under 15 words describing the tile overall>"}
Use an empty flags list if nothing qualifies. Coordinates are in the 1024x1024 tile.
