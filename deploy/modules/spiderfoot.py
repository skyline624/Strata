"""Expose the existing engine only on the private Unix socket of the Studio module."""
import runpy
import sys
import cherrypy

cherrypy.server.socket_file = "/tmp/spiderfoot.sock"
sys.path.insert(0, "/home/spiderfoot")
sys.argv = ["sf.py", "-l", "127.0.0.1:5001"]
runpy.run_path("/home/spiderfoot/sf.py", run_name="__main__")
